#!/usr/bin/env python3
"""Run a trained CIL checkpoint on a single image (CPU is fine).

    python scripts/predict_steering.py --checkpoint weights/carla_cosmos_best.pth \
        --image path/to/frame.jpg

Prints the normalized CARLA steering (-1 = full left, +1 = full right) that each
command branch would output for the image.
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "train"))

from cil_policy import IMAGE_TRANSFORM, CILPolicy  # noqa: E402
from model_cil import COMMAND_NAMES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    args = parser.parse_args()

    policy = CILPolicy(args.checkpoint, device="cpu")
    image = IMAGE_TRANSFORM(Image.open(args.image).convert("RGB")).unsqueeze(0)

    with torch.inference_mode():
        steering = policy.model.forward_all(image).squeeze(0).tolist()

    print(args.image.name)
    for index, name in COMMAND_NAMES.items():
        print(f"  {name:<11} steering = {steering[index]:+.4f}")


if __name__ == "__main__":
    main()
