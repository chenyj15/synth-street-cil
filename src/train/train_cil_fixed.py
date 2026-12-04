#!/usr/bin/env python3
"""Fine-tune CIL without overwriting the recovered baseline checkpoint."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import random
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from cil_policy import IMAGE_TRANSFORM, auto_device
from model_cil import CILAgent, COMMAND_NAMES, load_checkpoint


@dataclass(frozen=True)
class Sample:
    image_path: Path
    relative_path: str
    steering: float
    command: int
    episode: str


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--image-root",
        type=Path,
        help="Root prepended to image_path; defaults to the CSV directory",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=script_dir / "baseline" / "cil_agent_baseline.pth",
        help="Recovered baseline to fine-tune; this file is never modified",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--val-episodes",
        help="Comma-separated episode names; default is the last episode",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="One tiny epoch covering every available command",
    )
    return parser.parse_args()


def episode_from_path(relative: Path) -> str:
    for part in relative.parts:
        if part.lower().startswith("episode_"):
            return part
    raise ValueError(
        f"Cannot infer episode from {relative}; episode-level splitting is required"
    )


def resolve_image(image_root: Path, relative: Path) -> Path:
    candidates = [image_root / relative]
    if relative.parts and relative.parts[0] == "training_data_cil":
        candidates.append(image_root.joinpath(*relative.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Image is missing. Checked: " + ", ".join(str(path) for path in candidates)
    )


def read_samples(csv_path: Path, image_root: Path) -> list[Sample]:
    required = {"image_path", "steering", "command"}
    samples: list[Sample] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain {sorted(required)}; got {reader.fieldnames}")
        for line_number, row in enumerate(reader, start=2):
            relative = Path(row["image_path"])
            command = int(row["command"])
            steering = float(row["steering"])
            if command not in COMMAND_NAMES:
                raise ValueError(f"Invalid command at CSV line {line_number}: {command}")
            if not math.isfinite(steering) or not -1.0 <= steering <= 1.0:
                raise ValueError(f"Invalid steering at CSV line {line_number}: {steering}")
            samples.append(
                Sample(
                    image_path=resolve_image(image_root, relative),
                    relative_path=str(relative),
                    steering=steering,
                    command=command,
                    episode=episode_from_path(relative),
                )
            )
    if not samples:
        raise ValueError("CSV contains no samples")
    return samples


def command_counts(samples: Iterable[Sample]) -> dict[int, int]:
    counts = {command: 0 for command in COMMAND_NAMES}
    for sample in samples:
        counts[sample.command] += 1
    return counts


def split_by_episode(
    samples: list[Sample], requested: str | None
) -> tuple[list[Sample], list[Sample], list[str]]:
    episodes = sorted({sample.episode for sample in samples})
    if len(episodes) < 2:
        raise ValueError("At least two episodes are required for episode-level validation")
    if requested:
        validation_episodes = [item.strip() for item in requested.split(",") if item.strip()]
        unknown = sorted(set(validation_episodes) - set(episodes))
        if unknown:
            raise ValueError(f"Unknown validation episodes: {unknown}; available: {episodes}")
    else:
        validation_episodes = [episodes[-1]]
    validation_set = set(validation_episodes)
    train_samples = [sample for sample in samples if sample.episode not in validation_set]
    val_samples = [sample for sample in samples if sample.episode in validation_set]
    if not train_samples or not val_samples:
        raise ValueError("Both training and validation splits must be non-empty")
    return train_samples, val_samples, validation_episodes


def balanced_subset(samples: list[Sample], per_command: int) -> list[Sample]:
    result = []
    for command in COMMAND_NAMES:
        matches = [sample for sample in samples if sample.command == command]
        result.extend(matches[:per_command])
    return result


class CILDataset(Dataset):
    def __init__(self, samples: list[Sample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.image_path) as source:
            image = IMAGE_TRANSFORM(source.convert("RGB"))
        return (
            image,
            torch.tensor(sample.command, dtype=torch.long),
            torch.tensor([sample.steering], dtype=torch.float32),
        )


def make_train_loader(
    samples: list[Sample], batch_size: int, num_workers: int, seed: int, pin: bool
) -> DataLoader:
    counts = command_counts(samples)
    missing = [COMMAND_NAMES[key] for key, value in counts.items() if value == 0]
    if missing:
        raise ValueError(f"Training split is missing commands: {', '.join(missing)}")
    weights = torch.tensor([1.0 / counts[sample.command] for sample in samples])
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=len(samples),
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        CILDataset(samples),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin,
    )


def make_val_loader(
    samples: list[Sample], batch_size: int, num_workers: int, pin: bool
) -> DataLoader:
    return DataLoader(
        CILDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )


def metric_accumulator() -> dict:
    return {
        "count": 0,
        "squared_error": 0.0,
        "absolute_error": 0.0,
        "per_command": {
            command: {"count": 0, "squared_error": 0.0, "absolute_error": 0.0}
            for command in COMMAND_NAMES
        },
    }


def update_metrics(store: dict, predictions, targets, commands) -> None:
    errors = (predictions.detach() - targets.detach()).view(-1).cpu()
    command_values = commands.detach().view(-1).cpu()
    store["count"] += int(errors.numel())
    store["squared_error"] += float(torch.sum(errors**2))
    store["absolute_error"] += float(torch.sum(torch.abs(errors)))
    for command in COMMAND_NAMES:
        mask = command_values == command
        selected = errors[mask]
        if selected.numel() == 0:
            continue
        bucket = store["per_command"][command]
        bucket["count"] += int(selected.numel())
        bucket["squared_error"] += float(torch.sum(selected**2))
        bucket["absolute_error"] += float(torch.sum(torch.abs(selected)))


def finalize_metrics(store: dict) -> dict:
    def result(bucket: dict) -> dict:
        count = bucket["count"]
        if count == 0:
            return {"count": 0, "mse": None, "mae": None}
        return {
            "count": count,
            "mse": bucket["squared_error"] / count,
            "mae": bucket["absolute_error"] / count,
        }

    output = result(store)
    output["per_command"] = {
        COMMAND_NAMES[command]: result(store["per_command"][command])
        for command in COMMAND_NAMES
    }
    return output


def run_epoch(model, loader, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    criterion = nn.MSELoss()
    metrics = metric_accumulator()
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, commands, steering in loader:
            images = images.to(device, non_blocking=True)
            commands = commands.to(device, non_blocking=True)
            steering = steering.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(images, commands)
            loss = criterion(predictions, steering)
            if training:
                loss.backward()
                optimizer.step()
            update_metrics(metrics, predictions, steering, commands)
    return finalize_metrics(metrics)


def checkpoint_payload(model, optimizer, epoch, best_val_mse, metadata) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_mse": best_val_mse,
        "metadata": metadata,
    }


def save_history(history: list[dict], output_dir: Path) -> None:
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_mse", "train_mae", "val_mse", "val_mae"],
        )
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [row["train_mse"] for row in history], label="train MSE")
    plt.plot(epochs, [row["val_mse"] for row in history], label="validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("CIL steering loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    csv_path = args.csv.expanduser().resolve()
    image_root = (args.image_root or csv_path.parent).expanduser().resolve()
    init_checkpoint = args.init_checkpoint.expanduser().resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else Path.cwd() / "training_runs" / f"cil_{timestamp}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir == init_checkpoint.parent:
        raise ValueError("Output directory must not be the baseline directory")

    samples = read_samples(csv_path, image_root)
    train_samples, val_samples, val_episodes = split_by_episode(
        samples, args.val_episodes
    )
    full_train_counts = command_counts(train_samples)
    full_val_counts = command_counts(val_samples)
    if args.smoke_test:
        train_samples = balanced_subset(train_samples, per_command=2)
        val_samples = balanced_subset(val_samples, per_command=2)
        args.epochs = 1
        args.batch_size = min(args.batch_size, 8)
        if not train_samples or not val_samples:
            raise ValueError("Smoke-test subsets are empty")

    device = auto_device(args.device)
    pin_memory = device.type == "cuda"
    train_loader = make_train_loader(
        train_samples, args.batch_size, args.num_workers, args.seed, pin_memory
    )
    val_loader = make_val_loader(
        val_samples, args.batch_size, args.num_workers, pin_memory
    )

    model = CILAgent(pretrained_backbone=False).to(device)
    load_checkpoint(model, init_checkpoint, map_location=device)
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    metadata = {
        "source_csv": str(csv_path),
        "image_root": str(image_root),
        "init_checkpoint": str(init_checkpoint),
        "validation_episodes": val_episodes,
        "train_count": len(train_samples),
        "validation_count": len(val_samples),
        "full_train_command_counts": full_train_counts,
        "full_validation_command_counts": full_val_counts,
        "command_names": COMMAND_NAMES,
        "seed": args.seed,
        "image_size": [224, 224],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "balanced_training_sampler": True,
        "smoke_test": args.smoke_test,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps({**vars(args), **metadata}, default=str, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    print("Device:", device)
    print("Baseline (read only):", init_checkpoint)
    print("Output directory:", output_dir)
    print("Validation episodes:", val_episodes)
    print("Training command counts:", full_train_counts)
    print("Validation command counts:", full_val_counts)

    best_val_mse = math.inf
    history = []
    final_metrics = None
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        val_metrics = run_epoch(model, val_loader, device)
        final_metrics = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        row = {
            "epoch": epoch,
            "train_mse": train_metrics["mse"],
            "train_mae": train_metrics["mae"],
            "val_mse": val_metrics["mse"],
            "val_mae": val_metrics["mae"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train MSE={row['train_mse']:.6f}, MAE={row['train_mae']:.6f}; "
            f"val MSE={row['val_mse']:.6f}, MAE={row['val_mae']:.6f}"
        )
        if row["val_mse"] < best_val_mse:
            best_val_mse = row["val_mse"]
            torch.save(
                checkpoint_payload(model, optimizer, epoch, best_val_mse, metadata),
                output_dir / "best_model.pth",
            )
        torch.save(
            checkpoint_payload(model, optimizer, epoch, best_val_mse, metadata),
            output_dir / "last_model.pth",
        )

    save_history(history, output_dir)
    (output_dir / "final_metrics.json").write_text(
        json.dumps(final_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("Training complete. Baseline was not modified.")
    print("Best model:", output_dir / "best_model.pth")
    print("Metrics:", output_dir / "final_metrics.json")
    print("Loss curve:", output_dir / "loss_curve.png")


if __name__ == "__main__":
    main()
