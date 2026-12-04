# Full pipeline: setup, run order, and known failure modes

This is the GPU path (level 3 in the main README). It's written from the environment the results were actually produced in, including the problems I hit along the way.

## Environment

| Item | Value |
|---|---|
| OS | Ubuntu 22.04 |
| CARLA | 0.9.15, headless, Vulkan off-screen rendering |
| CARLA GPU | NVIDIA Tesla T4 is sufficient |
| AlpaSim | release `v2026.5`, base image `alpasim-base:0.87.0` |
| AlpaSim renderer | NuRec `nvcr.io/nvidia/nre/nre-ga:26.02` |
| AlpaSim GPU | **NVIDIA A100 40 GB**. The NuRec renderer image does not run on a T4. |
| NVIDIA driver | 580.178.04 |
| Python | 3.12 for the AlpaSim driver/adapter; CARLA 0.9.15 client in its own venv |

AlpaSim downloads gated NuRec scenes from Hugging Face. Export a token in the shell without writing it anywhere:

```bash
read -s -p "Hugging Face token: " HF_TOKEN; echo; export HF_TOKEN
```

The scripts expect this layout under `$HOME` on the VM:

```
~/software/CARLA_0.9.15/
~/software/alpasim-v2026.5/
~/cil_alpasim_adapter/          # = src/alpasim_adapter in this repo
~/cil_pipeline_fixed/           # = src/train in this repo, plus baseline/ and training_runs/<arm>/best_model.pth
~/cil_comparison_data/          # built training datasets per arm
~/alpasim_scene_list_50.txt     # = results/alpasim_50scene/alpasim_scene_list_50.txt
```

## Run order

### 1. Collect CARLA data (T4 VM)

Start CARLA with `-RenderOffScreen` (never `-nullrhi`, which produces blank frames), then:

```bash
python src/collect/collect_cil_fixed.py --smoke-test          # 20-frame sanity check
python src/collect/collect_cil_fixed.py                       # 3 episodes x 1,000 frames, Town01
python src/collect/collect_cil_right_fixed.py                 # 1,000-frame right-turn supplement
```

Each run writes `driving_log_cil.csv` (image path, steering, throttle, brake, speed, position, command), a per-frame manifest, and a `COMPLETE` marker only if QC passes.

Command IDs: `0 = Left, 1 = Right, 2 = Straight, 3 = LaneFollow`.

### 2. Cosmos re-rendering (teammate pipeline)

The 4,000 frames were re-rendered with an edge-controlled Cosmos 3 Nano pipeline: Canny edges of the source RGB at thresholds 30/90, 50 diffusion steps, guidance 3.0, control guidance 1.5, flow shift 10.0, seed 2026, 121 frames per chunk, at the native 224×224 framing. Output frame *n* corresponds to input frame *n*, so the CARLA labels carry over unchanged.

### 3. Build the training arms

| Arm | Training set | Epochs |
|---|---|---|
| CARLA-only | 3,000 CARLA frames (episodes 00, 01, 03_right) | 10 |
| Duplicated CARLA | the same 3,000, each listed twice | 5 |
| CARLA + Cosmos | 3,000 CARLA + their 3,000 Cosmos re-renders | 5 |
| Expanded CARLA | 3,000 CARLA + 3,000 new CARLA frames | 5 |

Validation for every arm is the held-out raw-CARLA `episode_02` (1,000 frames). `src/analysis/build_expanded_carla_dataset.py` assembles the Expanded arm and verifies by image hash that none of the new frames overlap the original dataset. See `results/training/expanded_carla_selection_manifest.json`.

### 4. Train

See [`src/train/README.md`](../src/train/README.md) for the shared configuration. Keep `best_model.pth` (lowest validation MSE) separate from `last_model.pth`. The formal comparison uses `best_model.pth`.

### 5. Closed-loop AlpaSim evaluation (A100 VM)

```bash
cd src/alpasim_adapter
./run_cil_alpasim.sh /abs/path/to/best_model.pth my_unique_label [scene_id]   # one scene
bash ../analysis/run_expanded_carla_50_batch.sh                                # 50 scenes, one model (set CHECKPOINT inside for other arms)
```

Run models **one at a time** on a single A100. Each label must be unique, because the script refuses to overwrite a run directory.

A successful run ends with `Session COMPLETED`, `runtime-0-1 exited with code 0`, and `Alpasim finished`. Exit codes 137/143 from the renderer/controller/physics containers during Compose shutdown are expected.

### 6. Aggregate

`src/analysis/aggregate_alpasim_four_way_50.py` parses every run's `metrics_results.txt`, writes the per-scene CSV and summary in `results/alpasim_50scene/`, and draws the figures. From that CSV onward, everything is CPU-only (`scripts/reproduce_results.py`).

## Known failure modes and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `grpc ... StatusCode.DEADLINE_EXCEEDED` when AlpaSim connects to the driver | The external driver listens on the host at port 6789, but `localhost` inside the runtime container is the container itself | Pass `wizard.debug_flags.use_localhost=true` (already in `run_cil_alpasim.sh`) |
| `CUDA error: no kernel image is available for execution on the device` | The NuRec renderer image doesn't support the T4 architecture | Run AlpaSim on an A100 |
| `Configuration CollectorConfiguration already exists in the cached kernels` | Renderer cache conflict (infrastructure, not the model) | Restart the renderer and rerun only that scene |
| `Invalid handle. Cannot load symbol cublasLtCreate` | Inherited `LD_LIBRARY_PATH` points PyTorch at the wrong cuBLAS | `env -u LD_LIBRARY_PATH python ...` |
| `Failed to initialize NVML: Driver/library version mismatch` | NVIDIA userspace libraries updated but the kernel module didn't | Reboot after driver updates |
| CARLA frames are all black | CARLA started with `-nullrhi` or no-rendering mode | Use `-RenderOffScreen`. The collector checks for this and aborts. |
