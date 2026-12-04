"""CIL steering network, kept state-dict compatible with the recovered model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torchvision.models as models


COMMAND_NAMES = {0: "Left", 1: "Right", 2: "Straight", 3: "LaneFollow"}


class CILAgent(nn.Module):
    """ResNet-18 CIL agent with one steering head per high-level command."""

    def __init__(self, pretrained_backbone: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
        self.backbone = models.resnet18(weights=weights)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.feature_extractor = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))
                for _ in range(4)
            ]
        )

    def forward_all(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone(images)
        shared = self.feature_extractor(features)
        return torch.cat([branch(shared) for branch in self.branches], dim=1)

    def forward(self, images: torch.Tensor, commands: torch.Tensor) -> torch.Tensor:
        commands = commands.long().view(-1)
        if commands.numel() != images.shape[0]:
            raise ValueError("There must be one command for every image")
        if torch.any((commands < 0) | (commands > 3)):
            raise ValueError("Commands must be integers in [0, 3]")
        return self.forward_all(images).gather(1, commands.view(-1, 1))


def _torch_load(path: Path, map_location: str | torch.device) -> Any:
    """Load old and new checkpoints across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def checkpoint_state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    """Accept the recovered raw state_dict or a new metadata checkpoint."""
    if not isinstance(payload, Mapping):
        raise TypeError("Checkpoint must contain a mapping")
    for key in ("model_state_dict", "state_dict"):
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            payload = nested
            break
    cleaned = {}
    for key, value in payload.items():
        if not isinstance(value, torch.Tensor):
            continue
        cleaned[key.removeprefix("module.")] = value
    if not cleaned:
        raise ValueError("Checkpoint contains no tensor state_dict")
    return cleaned


def load_checkpoint(
    model: nn.Module,
    checkpoint: str | Path,
    map_location: str | torch.device = "cpu",
) -> Any:
    path = Path(checkpoint).expanduser().resolve()
    payload = _torch_load(path, map_location)
    model.load_state_dict(checkpoint_state_dict(payload), strict=True)
    return payload


if __name__ == "__main__":
    agent = CILAgent(pretrained_backbone=False)
    output = agent(
        torch.randn(4, 3, 224, 224),
        torch.tensor([0, 1, 2, 3], dtype=torch.long),
    )
    print("Output shape:", tuple(output.shape))
