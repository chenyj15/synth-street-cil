#!/usr/bin/env python3
"""Reproduce the headline AlpaSim results from the per-scene CSV (CPU only).

    python scripts/reproduce_results.py            # print tables
    python scripts/reproduce_results.py --plot     # also write outputs/collision_free_rate.png
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis.paired_stats import (  # noqa: E402
    DISPLAY,
    MODES,
    REPO_ROOT,
    bootstrap_free_rate_difference,
    exact_mcnemar,
    load_rows,
    summary_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    rows = load_rows()

    print("AlpaSim closed-loop results, 50 fixed scenes, one rollout per model per scene\n")
    header = f"{'Model':<18}{'At-fault':>10}{'Coll-free':>11}{'Progress':>10}{'Plan dev':>10}{'Dist GT':>9}"
    print(header)
    print("-" * len(header))
    for entry in summary_table(rows):
        print(
            f"{entry['model']:<18}"
            f"{entry['at_fault_collisions']:>7}/50"
            f"{entry['collision_free_rate']:>10.0%}"
            f"{entry['progress_rel']:>10.4f}"
            f"{entry['plan_deviation']:>10.4f}"
            f"{entry['dist_to_gt_trajectory']:>9.4f}"
        )

    print("\nPaired at-fault comparisons (difference = B minus A in collision-free rate)\n")
    for pair_index, (mode_a, mode_b) in enumerate(combinations(MODES, 2)):
        a_only, b_only, p_value = exact_mcnemar(rows, mode_a, mode_b)
        # Same per-pair seed as the original aggregation script.
        observed, low, high = bootstrap_free_rate_difference(
            rows, mode_a, mode_b, seed=20261030 + pair_index
        )
        print(
            f"{DISPLAY[mode_a]:>16} vs {DISPLAY[mode_b]:<16}"
            f"  diff {observed * 100:+5.1f} pp"
            f"  95% CI [{low * 100:+5.1f}, {high * 100:+5.1f}]"
            f"  discordant {a_only}/{b_only}"
            f"  McNemar p={p_value:.4f}"
        )

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        table = summary_table(rows)
        colors = ["#9AA3A8", "#566168", "#08A6DF", "#F28E2B"]
        fig, ax = plt.subplots(figsize=(7, 4))
        rates = [entry["collision_free_rate"] * 100 for entry in table]
        bars = ax.bar([entry["model"] for entry in table], rates, color=colors)
        ax.bar_label(bars, labels=[f"{rate:.0f}%" for rate in rates], padding=3)
        ax.set_ylim(0, 100)
        ax.set_ylabel("At-fault collision-free rate (%)")
        ax.set_title("CIL policies on 50 fixed AlpaSim scenes")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        out = REPO_ROOT / "outputs/collision_free_rate.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"\nWrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
