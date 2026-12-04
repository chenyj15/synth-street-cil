"""Convert a CARLA CIL steering policy into an AlphaSim trajectory policy.

The recovered CIL model predicts one normalized CARLA steering command from a
single RGB image and a high-level navigation command. AlphaSim expects a short
trajectory in the ego/rig frame. This adapter uses the same constant-curvature
bicycle-model construction as AlphaSim's manual driver.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

from alpasim_driver.models.base import (
    BaseTrajectoryModel,
    DriveCommand,
    ModelInputValidationError,
    ModelPrediction,
    PredictionInput,
)
from alpasim_driver.schema import ModelConfig


logger = logging.getLogger(__name__)


class CILAgent(nn.Module):
    """ResNet-18 CIL agent matching the training checkpoint exactly."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=None)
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
        return self.forward_all(images).gather(1, commands.view(-1, 1))


def _torch_load(path: Path, map_location: torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError("Checkpoint must contain a mapping")
    for key in ("model_state_dict", "state_dict"):
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            payload = nested
            break
    cleaned = {
        str(key).removeprefix("module."): value
        for key, value in payload.items()
        if isinstance(value, torch.Tensor)
    }
    if not cleaned:
        raise ValueError("Checkpoint contains no tensor state_dict")
    return cleaned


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


# AlphaSim: LEFT=0, STRAIGHT=1, RIGHT=2, UNKNOWN=3.
# Recovered CIL: Left=0, Right=1, Straight=2, LaneFollow=3.
ALPASIM_TO_CIL_COMMAND = {
    DriveCommand.LEFT: 0,
    DriveCommand.RIGHT: 1,
    DriveCommand.STRAIGHT: 2,
    DriveCommand.UNKNOWN: 3,
}


class CILTrajectoryModel(BaseTrajectoryModel):
    """Single-camera CIL steering model with a deterministic trajectory adapter."""

    TRAJECTORY_HORIZON_S = 4.0
    WHEELBASE_M = 2.85

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "CILTrajectoryModel":
        return cls(
            checkpoint_path=model_cfg.checkpoint_path,
            device=device,
            camera_ids=camera_ids,
            context_length=context_length or 1,
            output_frequency_hz=output_frequency_hz,
        )

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: torch.device,
        camera_ids: list[str],
        context_length: int,
        output_frequency_hz: int,
    ) -> None:
        if len(camera_ids) != 1:
            raise ValueError("CILTrajectoryModel requires exactly one camera")
        if context_length != 1:
            raise ValueError("CILTrajectoryModel requires context_length=1")

        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"CIL checkpoint not found: {checkpoint}")

        self._device = device
        self._camera_ids = list(camera_ids)
        self._context_length = context_length
        self._output_frequency_hz = output_frequency_hz
        self._num_waypoints = max(
            1, int(self.TRAJECTORY_HORIZON_S * output_frequency_hz)
        )

        # Fixed adapter settings. Both comparison models use exactly the same
        # values; environment overrides are provided only for documented
        # sensitivity tests after the primary experiment.
        self._max_steering_rad = float(os.environ.get("CIL_MAX_STEERING_RAD", "0.4"))
        self._target_speed_mps = float(os.environ.get("CIL_TARGET_SPEED_MPS", "5.0"))
        self._turn_speed_mps = float(os.environ.get("CIL_TURN_SPEED_MPS", "3.0"))

        self._model = CILAgent().to(self._device)
        payload = _torch_load(checkpoint, self._device)
        self._model.load_state_dict(_state_dict(payload), strict=True)
        self._model.eval()
        self._checkpoint = checkpoint
        self._prediction_count = 0

        logger.info(
            "Loaded CIL checkpoint %s on %s; max_steering=%.3frad, "
            "straight_speed=%.2fm/s, turn_speed=%.2fm/s",
            checkpoint,
            self._device,
            self._max_steering_rad,
            self._target_speed_mps,
            self._turn_speed_mps,
        )

    @property
    def camera_ids(self) -> list[str]:
        return self._camera_ids

    @property
    def context_length(self) -> int:
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        return self._output_frequency_hz

    def _encode_command(self, command: DriveCommand) -> int:
        try:
            return ALPASIM_TO_CIL_COMMAND[DriveCommand(command)]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unsupported AlphaSim command: {command!r}") from exc

    def _prepare_image(self, prediction_input: PredictionInput) -> torch.Tensor:
        self._validate_cameras(prediction_input.camera_images)
        camera_id = self._camera_ids[0]
        frames = prediction_input.camera_images.get(camera_id, [])
        if not frames:
            raise ModelInputValidationError(f"No frame received for {camera_id}")
        _, rgb = frames[-1]
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ModelInputValidationError(
                f"Expected HxWx3 RGB image, received shape {rgb.shape}"
            )
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        image = Image.fromarray(rgb, mode="RGB")
        return IMAGE_TRANSFORM(image)

    def _trajectory_from_steering(
        self,
        carla_steer: float,
        command: DriveCommand,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        # CARLA steering uses negative=left and positive=right. AlphaSim's rig
        # frame has positive Y to the left, so invert the sign.
        normalized = float(np.clip(carla_steer, -1.0, 1.0))
        steering_rad = -normalized * self._max_steering_rad
        speed_mps = (
            self._turn_speed_mps
            if command in (DriveCommand.LEFT, DriveCommand.RIGHT)
            else self._target_speed_mps
        )

        dt = 1.0 / self._output_frequency_hz
        times = np.arange(1, self._num_waypoints + 1, dtype=np.float64) * dt
        if abs(steering_rad) < 1e-4:
            x = speed_mps * times
            y = np.zeros_like(x)
            headings = np.zeros_like(x)
        else:
            radius = self.WHEELBASE_M / math.tan(steering_rad)
            angular_velocity = speed_mps / radius
            angles = angular_velocity * times
            x = radius * np.sin(angles)
            y = radius * (1.0 - np.cos(angles))
            headings = angles

        trajectory = np.column_stack([x, y]).astype(np.float64, copy=False)
        return trajectory, headings.astype(np.float64, copy=False), steering_rad

    @torch.inference_mode()
    def predict_batch(
        self, prediction_inputs: list[PredictionInput]
    ) -> list[ModelPrediction]:
        if not prediction_inputs:
            return []

        images = torch.stack(
            [self._prepare_image(item) for item in prediction_inputs]
        ).to(self._device)
        command_ids = torch.tensor(
            [self._encode_command(item.command) for item in prediction_inputs],
            dtype=torch.long,
            device=self._device,
        )
        steering_predictions = self._model(images, command_ids).flatten().cpu().numpy()

        results: list[ModelPrediction] = []
        for item, cil_command, carla_steer in zip(
            prediction_inputs,
            command_ids.tolist(),
            steering_predictions.tolist(),
            strict=True,
        ):
            trajectory, headings, steering_rad = self._trajectory_from_steering(
                carla_steer, item.command
            )
            results.append(
                ModelPrediction(
                    trajectory_xy=trajectory,
                    headings=headings,
                    reasoning_text=None,
                )
            )
            self._prediction_count += 1
            if self._prediction_count <= 5 or self._prediction_count % 20 == 0:
                logger.info(
                    "CIL prediction %d: alpasim_command=%s cil_branch=%d "
                    "carla_steer=%+.5f alpha_steer_rad=%+.5f",
                    self._prediction_count,
                    item.command.name,
                    cil_command,
                    carla_steer,
                    steering_rad,
                )
        return results

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        return self.predict_batch([prediction_input])[0]

