"""Geometry-derived priority weights (distance from a pivot cell).

The pivot is the valid cell nearest a chosen field corner.  With ``d_v`` the
distance from a cell to the pivot and ``d_bar`` the mean of ``d_v`` over the
valid cells, the priority is

    w_tilde_v = 1 + d_v / d_bar        (Equation 4)
    w_v       = w_tilde_v / mean(w_tilde)

so the weights have mean 1 and increase monotonically with distance from the
pivot.  The pivot is a distance origin, not the location of maximum priority.

The weights are computed once on the full valid grid and then indexed with
the pilot, candidate and hold-out sets.  Computing them on a subset instead
would change both ``d_bar`` and the normalisation constant.
"""

from __future__ import annotations

import numpy as np

PIVOTS = ("top_left", "bottom_right")

_CORNER = {"top_left": "min", "bottom_right": "max"}


def pivot_cell(coords: np.ndarray, pivot: str = "top_left") -> int:
    """Index of the valid cell nearest the requested corner of the field."""
    if pivot not in PIVOTS:
        raise ValueError(f"pivot must be one of {PIVOTS}, got {pivot!r}")
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (n, 2)")

    pick = _CORNER[pivot]
    corner = np.array([getattr(coords[:, 0], pick)(), getattr(coords[:, 1], pick)()])
    dist = np.hypot(coords[:, 0] - corner[0], coords[:, 1] - corner[1])
    return int(np.argmin(dist))


def pivot_distance_weights(coords: np.ndarray, pivot: str = "top_left") -> np.ndarray:
    """Priority weights with mean 1, increasing with distance from ``pivot``.

    Parameters
    ----------
    coords : (n, 2) array
        Cell centres of the full valid grid, in metres.  The second column
        is the row coordinate and increases downwards (image convention).
    pivot : str
        One of ``top_left``, ``bottom_right``.

    Returns
    -------
    (n,) array
        ``w_v = (1 + d_v / d_bar) / mean(1 + d_v / d_bar)``.
    """
    if pivot not in PIVOTS:
        raise ValueError(f"pivot must be one of {PIVOTS}, got {pivot!r}")
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (n, 2)")

    origin = coords[pivot_cell(coords, pivot)]
    dist = np.hypot(coords[:, 0] - origin[0], coords[:, 1] - origin[1])
    d_bar = float(dist.mean())
    if d_bar <= 0:
        raise ValueError("mean distance must be positive (need at least two locations)")

    w_tilde = 1.0 + dist / d_bar
    return w_tilde / w_tilde.mean()


def normalise_weights(w: np.ndarray) -> np.ndarray:
    """Scale weights to mean 1 (no-op if already normalised)."""
    w = np.asarray(w, dtype=float)
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    mean = w.mean()
    if mean <= 0:
        raise ValueError("weights must have a positive mean")
    return w / mean
