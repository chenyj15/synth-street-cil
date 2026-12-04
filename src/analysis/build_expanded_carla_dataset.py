#!/usr/bin/env python3

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2

HOME = Path.home()

RAW_ROOT = HOME / "cil_comparison_data/raw_only"
RAW_CSV = RAW_ROOT / "driving_log_cil.csv"

NEW_ROOT = HOME / "expanded_carla_new3000_20261029"
NEW_CSV = NEW_ROOT / "driving_log_cil_new3000.csv"

FINAL_ROOT = (
    HOME
    / "cil_comparison_data"
    / "raw_plus_new_carla_20261029"
)
FINAL_IMAGES = FINAL_ROOT / "training_data_cil"
FINAL_CSV = FINAL_ROOT / "driving_log_cil.csv"
FINAL_MANIFEST = FINAL_ROOT / "dataset_manifest.json"

VAL_EPISODE = "episode_02"

FIELDS = [
    "image_path",
    "steering",
    "throttle",
    "brake",
    "speed_ms",
    "pos_x",
    "pos_y",
    "pos_z",
    "command",
]

EXPECTED_TRAIN_COUNTS = {
    0: 766,
    1: 1368,
    2: 686,
    3: 3180,
}

EXPECTED_VAL_COUNTS = {
    0: 741,
    1: 0,
    2: 174,
    3: 85,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise RuntimeError(
                f"Unexpected CSV schema in {path}: {reader.fieldnames}"
            )
        return list(reader)


if FINAL_ROOT.exists():
    raise RuntimeError(
        f"Final dataset already exists; refusing to overwrite: {FINAL_ROOT}"
    )

if not RAW_CSV.is_file():
    raise FileNotFoundError(RAW_CSV)

if not NEW_CSV.is_file():
    raise FileNotFoundError(NEW_CSV)

if not (NEW_ROOT / "SELECTION_VERIFIED").is_file():
    raise RuntimeError("New 3000-frame selection is not verified")

raw_rows = read_csv(RAW_CSV)
new_rows = read_csv(NEW_CSV)

if len(raw_rows) != 4000:
    raise RuntimeError(
        f"Expected 4000 original rows, found {len(raw_rows)}"
    )

if len(new_rows) != 3000:
    raise RuntimeError(
        f"Expected 3000 new rows, found {len(new_rows)}"
    )

FINAL_ROOT.mkdir(parents=True)
FINAL_IMAGES.mkdir()

print("Copying original images...")

for source_episode in sorted(
    (RAW_ROOT / "training_data_cil").iterdir()
):
    if not source_episode.is_dir():
        continue

    destination = FINAL_IMAGES / source_episode.name

    if destination.exists():
        raise RuntimeError(
            f"Episode collision: {destination}"
        )

    shutil.copytree(source_episode, destination)

print("Copying new selected images...")

for source_episode in sorted(
    (NEW_ROOT / "training_data_cil").iterdir()
):
    if not source_episode.is_dir():
        continue

    destination = FINAL_IMAGES / source_episode.name

    if destination.exists():
        raise RuntimeError(
            f"Episode collision: {destination}"
        )

    shutil.copytree(source_episode, destination)

all_rows = raw_rows + new_rows

with FINAL_CSV.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(all_rows)

seen_paths = set()
image_hashes = set()
train_counts = Counter()
val_counts = Counter()
episode_counts = Counter()

print("Validating 7000 images and labels...")

for index, row in enumerate(all_rows, start=2):
    relative = row["image_path"]

    if relative in seen_paths:
        raise RuntimeError(
            f"Duplicate image path at CSV row {index}: {relative}"
        )

    seen_paths.add(relative)

    image_path = FINAL_ROOT / relative

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Missing image at CSV row {index}: {image_path}"
        )

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None or image.shape != (224, 224, 3):
        raise RuntimeError(
            f"Invalid image {image_path}: "
            f"{None if image is None else image.shape}"
        )

    image_hash = sha256_file(image_path)

    if image_hash in image_hashes:
        raise RuntimeError(
            f"Duplicate image contents detected: {image_path}"
        )

    image_hashes.add(image_hash)

    episode = Path(relative).parent.name
    command = int(row["command"])

    episode_counts[episode] += 1

    if episode == VAL_EPISODE:
        val_counts[command] += 1
    else:
        train_counts[command] += 1

actual_files = sorted(FINAL_IMAGES.rglob("*.jpg"))

if len(all_rows) != 7000:
    raise RuntimeError(
        f"Expected 7000 rows, found {len(all_rows)}"
    )

if len(actual_files) != 7000:
    raise RuntimeError(
        f"Expected 7000 images, found {len(actual_files)}"
    )

if len(seen_paths) != 7000:
    raise RuntimeError(
        f"Expected 7000 unique paths, found {len(seen_paths)}"
    )

if len(image_hashes) != 7000:
    raise RuntimeError(
        f"Expected 7000 unique hashes, found {len(image_hashes)}"
    )

if sum(train_counts.values()) != 6000:
    raise RuntimeError(
        f"Expected 6000 train rows, found {sum(train_counts.values())}"
    )

if sum(val_counts.values()) != 1000:
    raise RuntimeError(
        f"Expected 1000 validation rows, found {sum(val_counts.values())}"
    )

if dict(sorted(train_counts.items())) != EXPECTED_TRAIN_COUNTS:
    raise RuntimeError(
        f"Unexpected training counts: {dict(train_counts)}"
    )

if {
    key: val_counts.get(key, 0)
    for key in range(4)
} != EXPECTED_VAL_COUNTS:
    raise RuntimeError(
        f"Unexpected validation counts: {dict(val_counts)}"
    )

provenance_destination = FINAL_ROOT / "provenance"
provenance_destination.mkdir()

shutil.copy2(
    NEW_ROOT / "selection_manifest.json",
    provenance_destination / "new3000_selection_manifest.json",
)

shutil.copy2(
    NEW_ROOT / "selected_frames_manifest.csv",
    provenance_destination / "new3000_selected_frames_manifest.csv",
)

if (NEW_ROOT / "provenance").is_dir():
    shutil.copytree(
        NEW_ROOT / "provenance",
        provenance_destination / "new3000_provenance",
    )

manifest = {
    "status": "verified",
    "purpose": "expanded unique-CARLA control dataset",
    "source_original_root": str(RAW_ROOT),
    "source_original_csv_sha256": sha256_file(RAW_CSV),
    "source_new_root": str(NEW_ROOT),
    "source_new_csv_sha256": sha256_file(NEW_CSV),
    "output_csv": str(FINAL_CSV),
    "output_csv_sha256": sha256_file(FINAL_CSV),
    "total_rows": len(all_rows),
    "total_images": len(actual_files),
    "unique_image_paths": len(seen_paths),
    "unique_image_hashes": len(image_hashes),
    "validation_episode": VAL_EPISODE,
    "train_rows": sum(train_counts.values()),
    "validation_rows": sum(val_counts.values()),
    "train_command_counts": {
        str(key): train_counts[key] for key in range(4)
    },
    "validation_command_counts": {
        str(key): val_counts[key] for key in range(4)
    },
    "episode_counts": dict(sorted(episode_counts.items())),
}

FINAL_MANIFEST.write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

(FINAL_ROOT / "DATASET_VERIFIED").write_text(
    "Expanded CARLA dataset passed row, image, hash, split, and command-count QC.\n",
    encoding="utf-8",
)

print()
print("EXPANDED CARLA DATASET VERIFIED")
print("=" * 72)
print("Dataset:", FINAL_ROOT)
print("Rows:", len(all_rows))
print("Images:", len(actual_files))
print("Unique hashes:", len(image_hashes))
print("Training rows:", sum(train_counts.values()))
print("Validation rows:", sum(val_counts.values()))
print("Training counts:", dict(sorted(train_counts.items())))
print(
    "Validation counts:",
    {key: val_counts.get(key, 0) for key in range(4)},
)
print("CSV SHA256:", sha256_file(FINAL_CSV))
