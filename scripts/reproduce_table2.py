"""Recompute the k = 40 design metrics reported in Table 2 of the manuscript.

Reads the derived 533-cell reference table and the fixed candidate / hold-out
split, builds the priority weights (Eq. 4), the Matern-3/2 covariance with the
published parameters, the fixed-pilot greedy design and the Gaussian-process
posterior, and prints the median metrics over the ten paired seeds.

    python scripts/reproduce_table2.py

Expected values (k = 40, hybrid criterion):

    bottom-right  wRMSE 0.0979   RMSE 0.1008   recall@10% 0.4352   coverage 0.1111
    top-left      wRMSE 0.1051   RMSE 0.1098   recall@10% 0.3241   coverage 0.0185
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdopt import (direct_coverage, greedy_hybrid, hotspot_recall,
                   hotspot_recall_within, pivot_distance_weights, posterior_mean,
                   weighted_rmse)

TILE_PX = 224.0
LENGTH_SCALE_PX = 330.0
SIGNAL_VAR = 0.021482753
NOISE_VAR = 0.001547091
ALPHA = 0.5
K_TOTAL = 40
N_SEEDS = 10
PIVOTS = ("top_left", "bottom_right")


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tile centres, reference values, candidate ids and hold-out ids."""
    table = pd.read_csv(ROOT / "data" / "cell_table_533.csv")
    coords = np.column_stack([table["x0_px"].to_numpy(float) + TILE_PX / 2.0,
                              table["y0_px"].to_numpy(float) + TILE_PX / 2.0])
    y = table["severity_class4_ratio"].to_numpy(float)
    split = json.loads((ROOT / "data" / "split_indices.json").read_text(encoding="utf-8"))
    cand = np.asarray(split.get("candidate_idx", split.get("candidates")), dtype=int)
    hold = np.asarray(split.get("holdout_idx", split.get("holdout")), dtype=int)
    return coords, y, cand, hold


def main() -> None:
    coords, y, cand, hold = load()
    n_pilot = min(8, max(2, round(0.2 * K_TOTAL)))
    hold_mask = np.zeros(y.size, dtype=bool)
    hold_mask[hold] = True

    rows = []
    for pivot in PIVOTS:
        w_all = pivot_distance_weights(coords, pivot=pivot)
        for i in range(N_SEEDS):
            seed = 20261007 + i
            pilot_pos = np.sort(np.random.default_rng(seed + 7777).choice(
                cand.size, n_pilot, replace=False))
            rest = np.setdiff1d(np.arange(cand.size), pilot_pos)
            pilot = cand[pilot_pos]
            candidates = cand[rest]

            # The additional cells are selected from the candidate pool only; the
            # pilot is added afterwards, as in the manuscript.
            design = greedy_hybrid(coords, w_all, np.empty(0, dtype=int), candidates,
                                   K_TOTAL - n_pilot, LENGTH_SCALE_PX,
                                   SIGNAL_VAR, NOISE_VAR, alpha=ALPHA)
            selected = np.concatenate([pilot, design.total]).astype(int)
            mu = float(y[pilot].mean())
            pred = posterior_mean(mu, coords[selected], y[selected], coords,
                                  LENGTH_SCALE_PX, SIGNAL_VAR, NOISE_VAR)
            err = pred[hold] - y[hold]
            rows.append({
                "pivot": pivot,
                "seed": seed,
                "wrmse": weighted_rmse(y[hold], pred[hold], w_all[hold]),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "recall10": hotspot_recall(pred, y, frac=0.10),
                "recall10_holdout": hotspot_recall_within(pred, y, hold_mask, frac=0.10),
                "coverage": direct_coverage(selected, y, frac=0.10),
            })

    frame = pd.DataFrame(rows)
    medians = frame.groupby("pivot")[["wrmse", "rmse", "recall10",
                                      "recall10_holdout", "coverage"]].median()
    print(medians.round(4).to_string())
    (ROOT / "out").mkdir(exist_ok=True)
    frame.to_csv(ROOT / "out" / "recomputed_k40.csv", index=False)
    print("\nExpected: BR 0.0979 / 0.1008 / 0.4352 / 0.1111 ; "
          "TL 0.1051 / 0.1098 / 0.3241 / 0.0185")


if __name__ == "__main__":
    main()
