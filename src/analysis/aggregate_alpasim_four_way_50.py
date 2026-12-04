#!/usr/bin/env python3

import csv
import hashlib
import math
import random
import statistics
from itertools import combinations
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = Path.home()

SCENE_LIST = HOME / "alpasim_scene_list_50.txt"
BASE_CSV = HOME / "alpasim_three_way_comparison_50scenes.csv"

OUTPUT_CSV = HOME / "alpasim_four_way_comparison_50scenes.csv"
OUTPUT_SUMMARY = (
    HOME / "alpasim_four_way_comparison_summary_50scenes.txt"
)
OUTPUT_SAFETY_PLOT = (
    HOME / "alpasim_four_way_collision_free_50scenes.png"
)
OUTPUT_LOSS_PLOT = (
    HOME / "cil_four_way_loss_comparison_matched_exposure.png"
)

MODES = ["raw", "duplicated", "mixed", "expanded"]

DISPLAY = {
    "raw": "CARLA-only",
    "duplicated": "Duplicated CARLA",
    "mixed": "CARLA + Cosmos",
    "expanded": "Expanded CARLA",
}

METRICS = [
    "collision_any",
    "collision_at_fault",
    "offroad",
    "offroad_or_collision_at_fault",
    "wrong_lane",
    "progress_rel",
    "plan_deviation",
    "dist_to_gt_trajectory",
    "dist_to_gt_location",
]

EVENT_METRICS = [
    "collision_at_fault",
    "offroad_or_collision_at_fault",
    "collision_any",
    "offroad",
    "wrong_lane",
]

CONTINUOUS_METRICS = [
    "progress_rel",
    "plan_deviation",
    "dist_to_gt_trajectory",
    "dist_to_gt_location",
]

LOWER_IS_BETTER = {
    "collision_any",
    "collision_at_fault",
    "offroad",
    "offroad_or_collision_at_fault",
    "wrong_lane",
    "plan_deviation",
    "dist_to_gt_trajectory",
    "dist_to_gt_location",
}

HIGHER_IS_BETTER = {"progress_rel"}

LOSS_RUNS = {
    "raw": {
        "path": HOME / (
            "cil_pipeline_fixed/training_runs/"
            "raw_continue_lr1e5_seed20261013/history.csv"
        ),
        "samples_per_epoch": 3000,
    },
    "duplicated": {
        "path": HOME / (
            "cil_pipeline_fixed/training_runs/"
            "duplicated_carla_continue_lr1e5_seed20261013/"
            "history.csv"
        ),
        "samples_per_epoch": 6000,
    },
    "mixed": {
        "path": HOME / (
            "cil_pipeline_fixed/training_runs/"
            "mixed_continue_lr1e5_seed20261013/history.csv"
        ),
        "samples_per_epoch": 6000,
    },
    "expanded": {
        "path": HOME / (
            "cil_pipeline_fixed/training_runs/"
            "expanded_carla_continue_lr1e5_seed20261013/"
            "history.csv"
        ),
        "samples_per_epoch": 6000,
    },
}

COLORS = {
    "raw": "#9AA3A8",
    "duplicated": "#566168",
    "mixed": "#08A6DF",
    "expanded": "#F28E2B",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_metrics_results(path):
    metrics = {}

    for line in Path(path).read_text(
        errors="replace"
    ).splitlines():
        if "│" not in line:
            continue

        fields = [field.strip() for field in line.split("│")]

        if len(fields) < 4:
            continue

        name = fields[1].strip("'\" ")

        if name not in METRICS:
            continue

        for token in fields[2:]:
            try:
                metrics[name] = float(token.strip())
                break
            except ValueError:
                continue

    return metrics


def find_expanded_result(scene_number):
    pattern = (
        "cil_expanded_carla_best_benchmark50_"
        f"s{scene_number:02d}_20261029*"
    )

    candidates = []

    for run_dir in sorted(
        (HOME / "alpasim_runs").glob(pattern)
    ):
        result = run_dir / "sim/aggregate/metrics_results.txt"

        if result.is_file():
            candidates.append(result)

    if not candidates:
        raise FileNotFoundError(
            f"No Expanded result for scene {scene_number}"
        )

    return max(candidates, key=lambda path: path.stat().st_mtime)


scenes = [
    line.strip()
    for line in SCENE_LIST.read_text().splitlines()
    if line.strip()
]

if len(scenes) != 50 or len(set(scenes)) != 50:
    raise RuntimeError("Expected 50 unique fixed scenes")

with BASE_CSV.open(newline="") as handle:
    base_rows = list(csv.DictReader(handle))

base_by_scene = {row["scene"]: row for row in base_rows}

if set(base_by_scene) != set(scenes):
    raise RuntimeError(
        "Existing three-way CSV does not match fixed 50 scenes"
    )

rows = []

for scene_number, scene in enumerate(scenes, start=1):
    base = base_by_scene[scene]

    row = {
        "scene": scene,
        "source": "fixed_50",
    }

    for mode in ["raw", "duplicated", "mixed"]:
        for metric in METRICS:
            key = f"{mode}_{metric}"

            if key not in base:
                raise RuntimeError(f"Missing base column: {key}")

            row[key] = float(base[key])

    result_path = find_expanded_result(scene_number)
    expanded_metrics = parse_metrics_results(result_path)

    missing = [
        metric
        for metric in METRICS
        if metric not in expanded_metrics
    ]

    if missing:
        raise RuntimeError(
            f"Expanded scene {scene_number} missing: {missing}"
        )

    for metric in METRICS:
        row[f"expanded_{metric}"] = expanded_metrics[metric]

    rows.append(row)


def finite_values(mode, metric):
    return [
        float(row[f"{mode}_{metric}"])
        for row in rows
        if math.isfinite(float(row[f"{mode}_{metric}"]))
    ]


def metric_mean(mode, metric):
    return statistics.fmean(finite_values(mode, metric))


def event_count(mode, metric):
    return sum(
        float(row[f"{mode}_{metric}"]) > 0
        for row in rows
    )


def exact_mcnemar(mode_a, mode_b):
    a_only = 0
    b_only = 0

    for row in rows:
        a_event = (
            float(row[f"{mode_a}_collision_at_fault"]) > 0
        )
        b_event = (
            float(row[f"{mode_b}_collision_at_fault"]) > 0
        )

        if a_event and not b_event:
            a_only += 1
        elif b_event and not a_event:
            b_only += 1

    discordant = a_only + b_only

    if discordant == 0:
        p_value = 1.0
    else:
        smaller = min(a_only, b_only)

        probability = sum(
            comb(discordant, index)
            for index in range(smaller + 1)
        ) / (2 ** discordant)

        p_value = min(1.0, 2 * probability)

    return a_only, b_only, p_value


def bootstrap_free_rate_difference(
    mode_a,
    mode_b,
    repetitions=20000,
    seed=20261030,
):
    # Positive means mode_b has a higher collision-free rate.
    differences = [
        float(row[f"{mode_a}_collision_at_fault"])
        - float(row[f"{mode_b}_collision_at_fault"])
        for row in rows
    ]

    observed = statistics.fmean(differences)
    rng = random.Random(seed)
    estimates = []

    for _ in range(repetitions):
        sample = [
            differences[rng.randrange(len(differences))]
            for _ in differences
        ]

        estimates.append(statistics.fmean(sample))

    estimates.sort()

    low_index = int(0.025 * (len(estimates) - 1))
    high_index = int(0.975 * (len(estimates) - 1))

    return observed, estimates[low_index], estimates[high_index]


def paired_wins(mode_a, mode_b, metric, tolerance=0.00005):
    a_wins = 0
    b_wins = 0
    ties = 0

    for row in rows:
        a_value = float(row[f"{mode_a}_{metric}"])
        b_value = float(row[f"{mode_b}_{metric}"])

        if not math.isfinite(a_value) or not math.isfinite(b_value):
            continue

        if abs(a_value - b_value) <= tolerance:
            ties += 1
            continue

        if metric in LOWER_IS_BETTER:
            if a_value < b_value:
                a_wins += 1
            else:
                b_wins += 1
        elif metric in HIGHER_IS_BETTER:
            if a_value > b_value:
                a_wins += 1
            else:
                b_wins += 1

    return a_wins, b_wins, ties


fieldnames = ["scene", "source"]

for mode in MODES:
    for metric in METRICS:
        fieldnames.append(f"{mode}_{metric}")

with OUTPUT_CSV.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

loss_data = {}

for mode, spec in LOSS_RUNS.items():
    with spec["path"].open(newline="") as handle:
        history = list(csv.DictReader(handle))

    train_mse = [float(row["train_mse"]) for row in history]
    val_mse = [float(row["val_mse"]) for row in history]
    exposure = [
        spec["samples_per_epoch"] * (index + 1)
        for index in range(len(history))
    ]

    best_index = min(
        range(len(val_mse)),
        key=val_mse.__getitem__,
    )

    loss_data[mode] = {
        "exposure": exposure,
        "train_mse": train_mse,
        "val_mse": val_mse,
        "best_val_mse": val_mse[best_index],
        "best_exposure": exposure[best_index],
        "final_val_mse": val_mse[-1],
    }

lines = []

lines.append("AlphaSim four-way comparison: 50 fixed scenes")
lines.append("=" * 92)
lines.append("")

lines.append("PRIMARY RESPONSIBILITY-AWARE SAFETY RESULT")
lines.append("-" * 92)

for mode in MODES:
    collisions = event_count(mode, "collision_at_fault")
    free_rate = 100 * (1 - collisions / len(rows))

    lines.append(
        f"{DISPLAY[mode]:18s} "
        f"At-fault collisions {collisions:2d}/50   "
        f"Collision-free rate {free_rate:5.1f}%"
    )

lines.append("")
lines.append("OTHER EVENT METRICS")
lines.append("-" * 92)
lines.append(
    f"{'Metric':36s} "
    f"{'CARLA':>9s} {'Duplicated':>12s} "
    f"{'Cosmos':>9s} {'Expanded':>10s}"
)

for metric in EVENT_METRICS:
    lines.append(
        f"{metric:36s} "
        f"{event_count('raw', metric):>6d}/50 "
        f"{event_count('duplicated', metric):>9d}/50 "
        f"{event_count('mixed', metric):>6d}/50 "
        f"{event_count('expanded', metric):>7d}/50"
    )

lines.append("")
lines.append("CONTINUOUS METRICS")
lines.append("-" * 92)
lines.append(
    f"{'Metric':36s} "
    f"{'CARLA':>10s} {'Duplicated':>12s} "
    f"{'Cosmos':>10s} {'Expanded':>10s}"
)

for metric in CONTINUOUS_METRICS:
    lines.append(
        f"{metric:36s} "
        f"{metric_mean('raw', metric):10.4f} "
        f"{metric_mean('duplicated', metric):12.4f} "
        f"{metric_mean('mixed', metric):10.4f} "
        f"{metric_mean('expanded', metric):10.4f}"
    )

lines.append("")
lines.append("SUPERVISED VALIDATION LOSS")
lines.append("-" * 92)
lines.append(
    f"{'Model':18s} {'Best val MSE':>15s} "
    f"{'Best exposure':>16s} {'Final val MSE':>15s}"
)

for mode in MODES:
    values = loss_data[mode]

    lines.append(
        f"{DISPLAY[mode]:18s} "
        f"{values['best_val_mse']:15.8f} "
        f"{values['best_exposure']:16,d} "
        f"{values['final_val_mse']:15.8f}"
    )

lines.append("")
lines.append("PAIRED AT-FAULT COMPARISONS")
lines.append("-" * 92)

for pair_index, (mode_a, mode_b) in enumerate(
    combinations(MODES, 2)
):
    a_only, b_only, p_value = exact_mcnemar(
        mode_a, mode_b
    )

    difference, ci_low, ci_high = (
        bootstrap_free_rate_difference(
            mode_a,
            mode_b,
            seed=20261030 + pair_index,
        )
    )

    lines.append(
        f"{DISPLAY[mode_a]} vs {DISPLAY[mode_b]}:"
    )
    lines.append(
        f"  {DISPLAY[mode_a]}-only at-fault: {a_only}; "
        f"{DISPLAY[mode_b]}-only at-fault: {b_only}"
    )
    lines.append(
        f"  Collision-free-rate difference "
        f"({DISPLAY[mode_b]} minus {DISPLAY[mode_a]}): "
        f"{difference * 100:+.1f} pp"
    )
    lines.append(
        f"  Paired bootstrap 95% CI: "
        f"[{ci_low * 100:+.1f}, {ci_high * 100:+.1f}]"
    )
    lines.append(
        f"  Exact McNemar p: {p_value:.4f}"
    )

lines.append("")
lines.append("PAIRED WINS: CARLA + COSMOS VS EXPANDED CARLA")
lines.append("-" * 92)

for metric in [
    "collision_at_fault",
    "collision_any",
    "wrong_lane",
    "progress_rel",
    "plan_deviation",
    "dist_to_gt_trajectory",
]:
    mixed_wins, expanded_wins, ties = paired_wins(
        "mixed", "expanded", metric
    )

    lines.append(
        f"{metric:36s} "
        f"Cosmos {mixed_wins:2d}   "
        f"Expanded {expanded_wins:2d}   "
        f"Ties {ties:2d}"
    )

mixed_only = []
expanded_only = []
both = []
neither = []

for row in rows:
    mixed_event = float(
        row["mixed_collision_at_fault"]
    ) > 0
    expanded_event = float(
        row["expanded_collision_at_fault"]
    ) > 0

    if mixed_event and not expanded_event:
        mixed_only.append(row["scene"])
    elif expanded_event and not mixed_event:
        expanded_only.append(row["scene"])
    elif mixed_event and expanded_event:
        both.append(row["scene"])
    else:
        neither.append(row["scene"])

lines.append("")
lines.append(
    "AT-FAULT DISCORDANT SCENES: "
    "CARLA + COSMOS VS EXPANDED CARLA"
)
lines.append("-" * 92)

lines.append(
    f"Cosmos collided, Expanded avoided: {len(mixed_only)}"
)
for scene in mixed_only:
    lines.append(f"  {scene}")

lines.append(
    f"Expanded collided, Cosmos avoided: {len(expanded_only)}"
)
for scene in expanded_only:
    lines.append(f"  {scene}")

lines.append(f"Both collided: {len(both)}")
for scene in both:
    lines.append(f"  {scene}")

lines.append("")
lines.append("INTERPRETATION GUARDRAIL")
lines.append("-" * 92)
lines.append(
    "Use collision_at_fault as the primary AlphaSim safety outcome."
)
lines.append(
    "The supervised validation episode is Raw CARLA and may favor "
    "in-domain Expanded CARLA data."
)
lines.append(
    "A confidence interval containing zero or a large paired-test "
    "p-value is not statistically conclusive."
)
lines.append(
    "Mixed vs Expanded answers a practical augmentation-choice "
    "question; it does not isolate appearance from trajectory diversity."
)

OUTPUT_SUMMARY.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8",
)

# Safety plot
collision_counts = [
    event_count(mode, "collision_at_fault")
    for mode in MODES
]
free_rates = [
    100 * (1 - count / 50)
    for count in collision_counts
]

fig, ax = plt.subplots(figsize=(10.5, 6.2))

bars = ax.bar(
    [DISPLAY[mode] for mode in MODES],
    free_rates,
    color=[COLORS[mode] for mode in MODES],
)

ax.set_ylim(0, 100)
ax.set_ylabel("At-fault collision-free rate (%)")
ax.set_title(
    "At-fault Collision-Free Rate on 50 Fixed AlphaSim Scenes",
    weight="bold",
)
ax.grid(axis="y", alpha=0.25)

for bar, rate, collisions in zip(
    bars, free_rates, collision_counts
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        rate + 2,
        f"{rate:.1f}%\n({collisions}/50 at-fault)",
        ha="center",
        va="bottom",
        weight="bold",
    )

fig.tight_layout()
fig.savefig(
    OUTPUT_SAFETY_PLOT,
    dpi=220,
    bbox_inches="tight",
)
plt.close(fig)

# Loss plot
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

for mode in MODES:
    values = loss_data[mode]

    axes[0].plot(
        values["exposure"],
        values["train_mse"],
        marker="o",
        linewidth=2.1,
        color=COLORS[mode],
        label=DISPLAY[mode],
    )

    axes[1].plot(
        values["exposure"],
        values["val_mse"],
        marker="o",
        linewidth=2.1,
        color=COLORS[mode],
        label=DISPLAY[mode],
    )

for axis, title in zip(
    axes,
    ["Training MSE", "Raw-CARLA Validation MSE"],
):
    axis.set_title(title, weight="bold")
    axis.set_xlabel(
        "Cumulative training-sample presentations"
    )
    axis.set_ylabel("MSE loss (lower is better)")
    axis.set_xlim(0, 31000)
    axis.set_xticks(
        [0, 6000, 12000, 18000, 24000, 30000]
    )
    axis.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(-3, -3),
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)

fig.suptitle(
    "CIL Loss Comparison at Matched Training Exposure",
    weight="bold",
    fontsize=16,
)
fig.tight_layout()
fig.savefig(
    OUTPUT_LOSS_PLOT,
    dpi=220,
    bbox_inches="tight",
)
plt.close(fig)

print("\n".join(lines))

print()
print("OUTPUTS")
print("=" * 92)

for path in [
    OUTPUT_CSV,
    OUTPUT_SUMMARY,
    OUTPUT_SAFETY_PLOT,
    OUTPUT_LOSS_PLOT,
]:
    print(f"{path}")
    print(f"  SHA256: {sha256_file(path)}")
