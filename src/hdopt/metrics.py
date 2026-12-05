"""Evaluation metrics used by the sampling example.

Definitions
-----------
weighted RMSE      sqrt( sum_i w_i (yhat_i - y_i)^2 / sum_i w_i )
hotspot recall     overlap between the top-q predicted and top-q reference
                   cells, divided by q (q = ceil(frac * n))
hold-out recall    the same overlap computed inside the held-out cells only
direct coverage    fraction of reference hotspot cells that are actually
                   selected for inspection
"""

from __future__ import annotations

import numpy as np


def weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    w = np.asarray(weights, dtype=float)
    if not (y_true.shape == y_pred.shape == w.shape):
        raise ValueError("y_true, y_pred and weights must have the same shape")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    return float(np.sqrt(np.sum(w * (y_pred - y_true) ** 2) / w.sum()))


def top_fraction_indices(values: np.ndarray, frac: float = 0.10) -> np.ndarray:
    """Indices of the highest ``frac`` share of ``values``.

    Ties are broken by ascending index so that results are reproducible.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty 1-D array")
    if not 0.0 < frac <= 1.0:
        raise ValueError("frac must lie in (0, 1]")
    q = max(1, int(np.ceil(frac * values.size)))
    order = np.lexsort((np.arange(values.size), -values))
    return np.sort(order[:q])


def hotspot_recall(pred: np.ndarray, ref: np.ndarray, frac: float = 0.10) -> float:
    """Overlap of top-``frac`` sets, divided by the number of hotspot cells."""
    pred_idx = top_fraction_indices(pred, frac)
    ref_idx = top_fraction_indices(ref, frac)
    return float(np.intersect1d(pred_idx, ref_idx).size / ref_idx.size)


def hotspot_recall_within(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray,
                          frac: float = 0.10) -> float:
    """Hotspot recall restricted to the cells flagged in ``mask``."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != np.asarray(ref).shape:
        raise ValueError("mask must match the reference field")
    return hotspot_recall(np.asarray(pred)[mask], np.asarray(ref)[mask], frac)


def direct_coverage(selected: np.ndarray, ref: np.ndarray, frac: float = 0.10) -> float:
    """Share of reference hotspot cells that appear in ``selected``."""
    selected = np.asarray(selected, dtype=int)
    ref_idx = top_fraction_indices(ref, frac)
    return float(np.intersect1d(np.unique(selected), ref_idx).size / ref_idx.size)
