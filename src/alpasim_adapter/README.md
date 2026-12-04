# CIL–AlphaSim adapter

This package registers a `cil` model with AlphaSim v2026.5 without editing the
AlphaSim repository. It loads the recovered four-branch ResNet-18 checkpoint,
uses the latest RGB frame, maps AlphaSim navigation commands to CIL branches,
and converts normalized CARLA steering into a four-second constant-curvature
trajectory for AlphaSim's controller.

## Fixed primary-experiment settings

- Input: one front camera, rectified to a square 90-degree pinhole view and
  resized to 224×224 with ImageNet normalization.
- Commands: AlphaSim Left → CIL Left (0), Right → Right (1), Straight →
  Straight (2), Unknown → LaneFollow (3).
- Steering sign: inverted because CARLA positive steering is right while the
  AlphaSim rig frame uses positive lateral displacement to the left.
- Trajectory: four-second bicycle-model arc at 10 Hz.
- Speed: 5 m/s on straight commands and 3 m/s on turns.
- Both checkpoints must use the identical adapter, scene list, and runtime
  configuration.

## One-scene smoke test

The shell that launches the test must already have `HF_TOKEN` exported.

```bash
./run_cil_alpasim.sh /absolute/path/to/checkpoint.pth raw_smoke
```

The script starts the external driver on port 6789, waits for it to become
ready, runs AlphaSim, stops the driver, and prints the metric/video paths.

Run the raw and mixed models sequentially. Never run both simultaneously on a
single A100.

