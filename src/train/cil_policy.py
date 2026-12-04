"""Reusable image-to-steering policy for CARLA and a future AlpaSim adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model_cil import CILAgent, COMMAND_NAMES, load_checkpoint


IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def auto_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CILPolicy:
    """Thin inference wrapper; input is an RGB uint8 image and command ID 0..3."""

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.device = auto_device(device)
        self.model = CILAgent(pretrained_backbone=False).to(self.device)
        load_checkpoint(self.model, checkpoint, map_location=self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, rgb_image: np.ndarray | Image.Image, command: int) -> float:
        if command not in COMMAND_NAMES:
            raise ValueError(f"Unknown CIL command: {command}")
        if isinstance(rgb_image, np.ndarray):
            if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
                raise ValueError("Expected an HxWx3 RGB array")
            image = Image.fromarray(rgb_image.astype(np.uint8, copy=False), mode="RGB")
        else:
            image = rgb_image.convert("RGB")
        tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(self.device)
        command_tensor = torch.tensor([command], dtype=torch.long, device=self.device)
        return float(self.model(tensor, command_tensor).item())
