# Synth Street: Can photorealistic synthetic data make a driving policy safer?

I trained a Conditional Imitation Learning (CIL) driving policy **only on simulator data** (CARLA), then tested it closed-loop in **neural reconstructions of real-world drives** (NVIDIA AlpaSim). The question: does adding NVIDIA Cosmos photorealistic re-renders of the same CARLA frames help more than just collecting more CARLA data?

<p align="center">
  <img src="assets/alpasim_cosmos_vs_expanded.gif" width="760" alt="Same AlpaSim scene, two policies: CARLA+Cosmos avoids an at-fault collision that Expanded CARLA causes">
  <br><em>Same real-world scene, two policies. Left: trained with Cosmos re-renders (no at-fault collision). Right: trained with extra CARLA data (at-fault collision).</em>
</p>

**Capstone project, M.S. in Applied Data Science, University of Chicago (2026)**, part of the *Synth Street* team project with industry partner HERE Technologies. This repo covers my part of it: the driving-policy track. See [Project context](#project-context) for the full team project.

---

## Results at a glance

Four training arms with **identical training exposure** (30,000 sample presentations each), the same initialization, seed, optimizer and validation episode, each evaluated on the **same 50 fixed AlpaSim scenes**:

| Training arm | What's added to the 3,000 CARLA frames | At-fault collisions ↓ | Collision-free rate ↑ | Progress ↑ | Dist. to GT traj. ↓ |
|---|---|:-:|:-:|:-:|:-:|
| CARLA-only | (nothing, 10 epochs) | 14/50 | 72% | 0.740 | 2.34 |
| Duplicated CARLA | the same 3,000 frames again | 14/50 | 72% | 0.754 | 1.71 |
| **CARLA + Cosmos** | 3,000 Cosmos photoreal re-renders | **11/50** | **78%** | 0.744 | 2.31 |
| Expanded CARLA | 3,000 *new* CARLA frames | 12/50 | 76% | **0.755** | **1.66** |

<p align="center"><img src="assets/alpasim_four_way_collision_free_50scenes.png" width="620" alt="Collision-free rate by training arm"></p>

**What I take from it:**

1. **More of the same data does nothing.** Duplicated CARLA = CARLA-only on safety (72% vs 72%). This control arm argues against "Cosmos helps only because the model saw more images."
2. **Cosmos re-renders gave the best safety result; new CARLA trajectories gave the best driving-quality result.** Cosmos adds *visual* diversity to existing trajectories. New CARLA data adds *behavioral* diversity. They improve different things.
3. **The safety differences are directional, not statistically significant.** Paired exact McNemar p = 0.375 (Cosmos vs CARLA-only), bootstrap 95% CI for the rate difference [−2, +16] pp. 10 of the 50 scenes are failed by *every* arm, which points to a policy limitation (steering-only, no learned braking) more than a data one.

Every number above is recomputed on a laptop by `python scripts/reproduce_results.py` (see [Reproducing](#reproducing)).

---

## What I built

```mermaid
flowchart LR
    A["CARLA 0.9.15 collector<br/>synchronous 10 Hz, per-tick QC"] --> B["4,000 labelled frames<br/>224×224 RGB + steering + command"]
    B -->|teammate pipeline| C["Cosmos 3 Nano<br/>edge-controlled re-render<br/>labels kept frame-for-frame"]
    B --> D["4 matched-exposure<br/>training arms"]
    C --> D
    A2["+3,000 new CARLA frames<br/>hash-deduplicated"] --> D
    D --> E["CIL policy<br/>ResNet-18 + 4 command branches"]
    E --> F["CIL → AlpaSim adapter<br/>steering → 4 s trajectory"]
    F --> G["AlpaSim closed loop<br/>50 fixed real-world scenes"]
    G --> H["Paired stats<br/>McNemar + bootstrap"]
```

| Component | Where | Highlights |
|---|---|---|
| **CARLA data collection** | [`src/collect/`](src/collect) | Synchronous mode with exact frame-to-tick matching (no dropped or misaligned frames); automatic QC refuses to mark a run complete if labels are degenerate (e.g. every command is LaneFollow, or steering has no variance). A right-turn supplement script forces right-heavy Traffic Manager routes to fix a command-imbalance problem in the original data. |
| **Training** | [`src/train/`](src/train) | Fine-tuning script with an episode-level train/validation split (no frame leakage), command-balanced sampling, and best/last checkpoints that never overwrite the baseline. Four arms with matched training exposure, including the Duplicated-CARLA control arm. |
| **CIL → AlpaSim adapter** | [`src/alpasim_adapter/`](src/alpasim_adapter) | Plugs a CARLA-trained steering policy into AlpaSim *without modifying AlpaSim*. Rectifies AlpaSim's 120° f-theta camera to the 90° pinhole view the policy was trained on, maps navigation commands to CIL branches, fixes the CARLA↔AlpaSim steering sign convention, and converts one steering value into a 4-second constant-curvature bicycle-model trajectory. |
| **Evaluation & statistics** | [`src/analysis/`](src/analysis), [`notebooks/`](notebooks) | Sequential batch runner for the 50-scene benchmark on an A100, aggregation of AlpaSim's responsibility-aware metrics, and paired significance tests. At-fault collision was fixed as the primary endpoint *before* looking at the 50-scene results. |

---

## Reproducing

The full pipeline needs a CARLA GPU server, Cosmos, and an A100 for AlpaSim's neural renderer, so the repo is organized into three levels:

| Level | What you can do | Needs |
|---|---|---|
| **1. Results** | Recompute every table, CI and p-value from the per-scene CSV | Python 3.10+, ~10 seconds on CPU |
| **2. Model** | Run a trained checkpoint on an image | CPU + PyTorch, checkpoint from Releases |
| **3. Full pipeline** | Collect → train → closed-loop AlpaSim evaluation | GPU VMs, see [`docs/reproduce.md`](docs/reproduce.md) |

```bash
# Level 1
pip install -r requirements.txt
python scripts/reproduce_results.py
jupyter notebook notebooks/results_walkthrough.ipynb   # guided walkthrough with plots

# Level 2 (checkpoints are ~135 MB each, distributed via GitHub Releases, not git)
pip install torch torchvision pillow
python scripts/predict_steering.py --checkpoint weights/<arm>_best.pth --image frame.jpg
```

---

## Repository layout

```
├── src/
│   ├── collect/            CARLA data collection + right-turn supplement (QC built in)
│   ├── alpasim_adapter/    CIL → AlpaSim driver plugin (pip-installable)
│   ├── analysis/           Dataset building, batch evaluation, aggregation, paired stats
│   └── train/              CIL model, training script, CARLA closed-loop evaluator
├── results/
│   ├── alpasim_50scene/    Per-scene metrics for all 4 arms + original summary
│   ├── alpasim_10scene_pilot/  Earlier 2-arm pilot (kept separate from the formal result)
│   └── training/           Final train/validation metrics per arm, dataset provenance
├── notebooks/results_walkthrough.ipynb
├── scripts/                reproduce_results.py, predict_steering.py
├── docs/reproduce.md       Full GPU setup, run order, known failure modes and fixes
└── assets/                 Figures and GIFs
```

---

## Limitations

- **One training seed and one rollout per scene.** The safety ranking needs more seeds and scenes to become conclusive.
- **Steering-only policy.** Speed comes from a fixed controller (5 m/s straight, 3 m/s turns), so the policy cannot learn to brake for obstacles. Many shared collisions likely come from this.
- **Validation is raw-CARLA imagery**, which naturally favors the Expanded-CARLA arm on validation MSE (0.000152 vs ~0.00024 for the others). That's why the closed-loop metrics are the primary result.
- **Cosmos vs Expanded is a practical comparison**, not a clean isolation of appearance from trajectory diversity.

---

## Project context

*Synth Street* asked whether high-definition map data can be turned into photorealistic, automatically labelled training data by pairing CARLA with NVIDIA Cosmos. The team project had three tracks: the Cosmos rendering pipeline, MapTR vector-map perception trained on synthetic data, and the driving-policy evaluation in this repo.

<p align="center"><img src="assets/cosmos_weather_transfer.gif" width="640" alt="Cosmos re-rendering a CARLA scene under different weather"><br><em>Team pipeline: Cosmos re-renders a CARLA scene under new conditions while geometry, and therefore labels, stay fixed.</em></p>

**Team:** Mukul Ramesh, Rohan Muralidhar, Vicky (Yunjia) Chen, Ellie Yang. **Supervisor:** Sanjay Boddhu. The Cosmos re-rendering and MapTR work were teammates' contributions. This repository contains only my code and results. All data used is publicly available (CARLA towns and AlpaSim's public NuRec scenes).

## Acknowledgements

[CARLA](https://carla.org) · [NVIDIA AlpaSim](https://github.com/NVlabs/alpasim) · [NVIDIA Cosmos](https://www.nvidia.com/en-us/ai/cosmos/) · Codevilla et al., *End-to-end Driving via Conditional Imitation Learning* (ICRA 2018)
