"""Minimal end-to-end example on synthetic data.

Run with:  python examples/run_demo.py
"""

from __future__ import annotations

import numpy as np

from hdopt import (a_optimal_greedy, direct_coverage, greedy_hybrid,
                   hotspot_recall, hotspot_recall_within, make_synthetic_field,
                   nearest_neighbour, pivot_distance_weights, posterior_mean,
                   split_cells, uniform_random, weighted_rmse)

LENGTH_SCALE_M = 6.0
SIGNAL_VAR = 0.05
NOISE_VAR = 0.002
ALPHA = 0.5
K_TOTAL = 20
PILOT_SIZE = 8


def main() -> None:
    field = make_synthetic_field(n_rows=12, n_cols=12, seed=0)
    coords = field["coords"]
    truth = field["severity"]
    weights = pivot_distance_weights(coords, pivot="top_left")

    split = split_cells(len(truth), pilot_size=PILOT_SIZE, holdout_frac=0.2, seed=20260101)
    pilot, candidates, holdout = split["pilot"], split["candidates"], split["holdout"]

    methods = {
        "hybrid (alpha=0.5)": greedy_hybrid(coords, weights, pilot, candidates, K_TOTAL,
                                            LENGTH_SCALE_M, SIGNAL_VAR, NOISE_VAR, alpha=ALPHA),
        "A-optimal": a_optimal_greedy(coords, pilot, candidates, K_TOTAL,
                                      LENGTH_SCALE_M, SIGNAL_VAR, NOISE_VAR),
        "uniform random": uniform_random(candidates, pilot, K_TOTAL, np.random.default_rng(7)),
        "nearest neighbour": nearest_neighbour(coords, pilot, candidates, K_TOTAL,
                                               pivot_corner=(coords[:, 0].min(), coords[:, 1].min())),
    }

    header = f"{'method':24s} {'wRMSE':>8s} {'recall@10%':>11s} {'holdout':>8s} {'coverage':>9s}"
    print(header)
    print("-" * len(header))
    for name, design in methods.items():
        selected = design.total
        mu = float(truth[selected].mean())
        pred = posterior_mean(mu, coords[selected], truth[selected], coords,
                              LENGTH_SCALE_M, SIGNAL_VAR, NOISE_VAR)

        wrmse = weighted_rmse(truth, pred, weights)
        recall = hotspot_recall(pred, truth, frac=0.10)
        hold_mask = np.zeros(len(truth), dtype=bool)
        hold_mask[holdout] = True
        recall_hold = hotspot_recall_within(pred, truth, hold_mask, frac=0.10)
        coverage = direct_coverage(selected, truth, frac=0.10)
        print(f"{name:24s} {wrmse:8.4f} {recall:11.3f} {recall_hold:8.3f} {coverage:9.3f}")

    print("\nDesign size:", K_TOTAL, "| pilot:", PILOT_SIZE,
          "| candidates:", candidates.size, "| hold-out:", holdout.size)
    print("All numbers come from synthetic data generated in this script.")


if __name__ == "__main__":
    main()
