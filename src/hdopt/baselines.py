"""Baseline selection rules used for comparison.

All rules return a :class:`~hdopt.design.DesignResult` so that the evaluation
code can treat them identically.
"""

from __future__ import annotations

import numpy as np

from .design import DesignResult
from .gp import posterior_variance


def a_optimal_greedy(coords: np.ndarray, pilot: np.ndarray, candidates: np.ndarray,
                     n_total: int, length_scale: float, signal_var: float,
                     noise_var: float) -> DesignResult:
    """Greedy A-optimal: minimise the posterior variance.

    The variance is averaged over all cells that are not part of the design,
    which is the usual prediction-oriented A-optimal target.
    """
    coords = np.asarray(coords, dtype=float)
    pilot = np.asarray(pilot, dtype=int)
    candidates = np.asarray(candidates, dtype=int)
    n_additional = int(n_total) - pilot.size

    trace_all = np.arange(coords.shape[0])
    chosen: list[int] = []
    current = pilot.copy()
    available = list(candidates)
    for _ in range(n_additional):
        best_value, best_pos = np.inf, -1
        for pos, cell in enumerate(available):
            design = np.append(current, cell)
            evaluation = np.setdiff1d(trace_all, design)
            var = posterior_variance(coords[design], coords[evaluation],
                                     length_scale, signal_var, noise_var)
            value = float(np.mean(var))
            if value < best_value:
                best_value, best_pos = value, pos
        cell = available.pop(best_pos)
        chosen.append(cell)
        current = np.append(current, cell)

    return DesignResult(pilot=pilot, selected=np.asarray(chosen, dtype=int))


def uniform_random(candidates: np.ndarray, pilot: np.ndarray, n_total: int,
                   rng: np.random.Generator) -> DesignResult:
    """Uniform random selection without replacement."""
    candidates = np.asarray(candidates, dtype=int)
    pilot = np.asarray(pilot, dtype=int)
    n_additional = int(n_total) - pilot.size
    chosen = rng.choice(candidates, size=n_additional, replace=False)
    return DesignResult(pilot=pilot, selected=np.sort(chosen).astype(int))


def nearest_neighbour(coords: np.ndarray, pilot: np.ndarray, candidates: np.ndarray,
                      n_total: int, pivot_corner: tuple[float, float]) -> DesignResult:
    """Select the candidates closest to a given corner of the field."""
    coords = np.asarray(coords, dtype=float)
    candidates = np.asarray(candidates, dtype=int)
    pilot = np.asarray(pilot, dtype=int)
    n_additional = int(n_total) - pilot.size
    corner = np.asarray(pivot_corner, dtype=float)
    dist = np.hypot(coords[candidates, 0] - corner[0], coords[candidates, 1] - corner[1])
    order = np.argsort(dist, kind="stable")[:n_additional]
    return DesignResult(pilot=pilot, selected=candidates[order].astype(int))
