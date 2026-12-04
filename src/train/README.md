# Training and CARLA-side evaluation

| File | Purpose |
|---|---|
| `model_cil.py` | ResNet-18 CIL network with one steering head per command. State-dict compatible with the baseline checkpoint. |
| `cil_policy.py` | Inference wrapper: RGB image + command ID → steering. Shared by CARLA evaluation and the AlpaSim adapter. |
| `train_cil_fixed.py` | Fine-tuning with an episode-level split, command-balanced sampling, separate best/last checkpoints, CSV/JSON metrics and a loss curve. Never overwrites the starting checkpoint. |
| `deploy_cil_fixed.py` | Closed-loop evaluation inside CARLA. The model has exclusive steering control (no Traffic Manager autopilot). Records collisions, lane invasions, distance, speed and route progress. |

Run the scripts from this directory, since they import each other directly.

## Configuration shared by all four arms

All arms continue training from the same baseline checkpoint with the same settings. Only the training set and the number of epochs differ, so every arm gets the same number of sample presentations.

| Setting | Value |
|---|---|
| Architecture | ResNet-18 backbone → 512-d shared MLP (ReLU, dropout 0.3) → 4 command branches (512→128→1) |
| Input | One front RGB frame, 224×224, 90° FOV, ImageNet normalization |
| Target / loss | Normalized CARLA steering in [−1, 1], MSE on the branch selected by the command |
| Optimizer | AdamW, learning rate 1e-5, weight decay 1e-4 |
| Batch size | 32 |
| Seed | 20261013 |
| Sampling | `WeightedRandomSampler` balancing Left / Right / Straight / LaneFollow |
| Validation | Held-out raw-CARLA `episode_02` (1,000 frames), split at episode level |
| Exposure | 3,000 frames × 10 epochs (CARLA-only) or 6,000 frames × 5 epochs (other arms) = 30,000 presentations |
| Checkpoints | `best_model.pth` (lowest validation MSE) and `last_model.pth`. Evaluation uses `best_model.pth`. |

Example (CARLA + Cosmos arm):

```bash
python train_cil_fixed.py \
  --csv ~/cil_comparison_data/raw_plus_cosmos/driving_log_cil.csv \
  --image-root ~/cil_comparison_data/raw_plus_cosmos \
  --init-checkpoint baseline/cil_agent_baseline.pth \
  --output-dir training_runs/mixed_continue_lr1e5_seed20261013 \
  --val-episodes episode_02 \
  --epochs 5 --batch-size 32 --learning-rate 1e-5 --seed 20261013
```

Use `--epochs 10` for CARLA-only. Add `--smoke-test` for a quick one-epoch sanity check on a few samples. The baseline checkpoint (~47 MB) is distributed with the other weights via GitHub Releases.

## Results

Final per-arm metrics, including a per-command breakdown, are in [`../../results/training/`](../../results/training).

| Arm | Best validation MSE |
|---|---|
| CARLA-only | 0.000242 |
| Duplicated CARLA | 0.000236 |
| CARLA + Cosmos | 0.000238 |
| Expanded CARLA | 0.000152 |

![Training and validation loss at matched exposure](../../assets/cil_four_way_loss_comparison_matched_exposure.png)
