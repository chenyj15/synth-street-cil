"""CPU-only statistics for the 50-scene AlpaSim comparison.

Everything here runs from the per-scene CSV in ``results/alpasim_50scene`` and
needs only the Python standard library. The bootstrap and McNemar procedures
are the same ones used by ``aggregate_alpasim_four_way_50.py`` on the GPU VM,
with the same seed, so the numbers reproduce the original summary exactly.
"""

from __future__ import annotations

import csv
import random
import statistics
from math import comb
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO_ROOT / "results/alpasim_50scene/alpasim_four_way_comparison_50scenes.csv"

MODES = ["raw", "duplicated", "mixed", "expanded"]

DISPLAY = {
    "raw": "CARLA-only",
    "duplicated": "Duplicated CARLA",
    "mixed": "CARLA + Cosmos",
    "expanded": "Expanded CARLA",
}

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


def load_rows(path: str | Path = DEFAULT_CSV) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 50 or len({row["scene"] for row in rows}) != 50:
        raise ValueError("Expected 50 unique scenes")
    return rows


def event_count(rows, mode: str, metric: str) -> int:
    return sum(float(row[f"{mode}_{metric}"]) > 0 for row in rows)


def collision_free_rate(rows, mode: str) -> float:
    return 1.0 - event_count(rows, mode, "collision_at_fault") / len(rows)


def metric_mean(rows, mode: str, metric: str) -> float:
    return statistics.fmean(float(row[f"{mode}_{metric}"]) for row in rows)


def exact_mcnemar(rows, mode_a: str, mode_b: str) -> tuple[int, int, float]:
    """Two-sided exact McNemar test on paired at-fault collision outcomes.

    Returns (scenes where only A collided, scenes where only B collided, p).
    """
    a_only = b_only = 0
    for row in rows:
        a_event = float(row[f"{mode_a}_collision_at_fault"]) > 0
        b_event = float(row[f"{mode_b}_collision_at_fault"]) > 0
        if a_event and not b_event:
            a_only += 1
        elif b_event and not a_event:
            b_only += 1

    discordant = a_only + b_only
    if discordant == 0:
        return a_only, b_only, 1.0
    smaller = min(a_only, b_only)
    tail = sum(comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return a_only, b_only, min(1.0, 2 * tail)


def bootstrap_free_rate_difference(
    rows,
    mode_a: str,
    mode_b: str,
    repetitions: int = 20000,
    seed: int = 20261030,
) -> tuple[float, float, float]:
    """Paired bootstrap of the collision-free-rate difference (B minus A).

    Scenes are resampled with replacement, keeping each scene's pair of
    outcomes together. Returns (observed, 2.5th percentile, 97.5th percentile).
    """
    differences = [
        float(row[f"{mode_a}_collision_at_fault"])
        - float(row[f"{mode_b}_collision_at_fault"])
        for row in rows
    ]
    observed = statistics.fmean(differences)
    rng = random.Random(seed)
    estimates = sorted(
        statistics.fmean(differences[rng.randrange(len(differences))] for _ in differences)
        for _ in range(repetitions)
    )
    low = estimates[int(0.025 * (len(estimates) - 1))]
    high = estimates[int(0.975 * (len(estimates) - 1))]
    return observed, low, high


def summary_table(rows) -> list[dict[str, object]]:
    table = []
    for mode in MODES:
        entry: dict[str, object] = {"model": DISPLAY[mode]}
        entry["at_fault_collisions"] = event_count(rows, mode, "collision_at_fault")
        entry["collision_free_rate"] = collision_free_rate(rows, mode)
        for metric in CONTINUOUS_METRICS[:3]:
            entry[metric] = metric_mean(rows, mode, metric)
        table.append(entry)
    return table
