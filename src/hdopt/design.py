"""Greedy construction of the geometry-weighted hybrid D-optimal design.

The design set is ``S = P ∪ D``: a fixed pilot set ``P`` (already observed)
plus ``D`` additional cells chosen greedily.  The criterion is

    Phi_alpha(S) = alpha * F0(S) + (1 - alpha) * F_W(S)

with ``F0`` the unweighted log-determinant information and ``F_W`` its
priority-weighted counterpart.  ``alpha = 0`` is the weighted-only special
case; ``alpha = 1`` is the unweighted D-optimal design.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gp import logdet_information, matern32


@dataclass
class DesignResult:
    """Container for one design run."""

    pilot: np.ndarray
    selected: np.ndarray
    objective_trace: list[float] = field(default_factory=list)

    @property
    def total(self) -> np.ndarray:
        return np.concatenate([self.pilot, self.selected]).astype(int)

    @property
    def objective(self) -> float:
        return self.objective_trace[-1] if self.objective_trace else float("nan")


def objective(coords: np.ndarray, weights: np.ndarray, idx: np.ndarray,
              length_scale: float, signal_var: float, noise_var: float,
              alpha: float) -> float:
    """Evaluate Phi_alpha on the set ``idx``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    k_ss = matern32(coords[idx], coords[idx], length_scale, signal_var)
    f0 = logdet_information(k_ss, noise_var)
    fw = logdet_information(k_ss, noise_var, weights=weights[idx])
    return alpha * f0 + (1.0 - alpha) * fw


def greedy_hybrid(coords: np.ndarray, weights: np.ndarray, pilot: np.ndarray,
                  candidates: np.ndarray, n_total: int, length_scale: float,
                  signal_var: float, noise_var: float, alpha: float = 0.5
                  ) -> DesignResult:
    """Greedily add ``n_total - len(pilot)`` cells to the fixed pilot set.

    Parameters
    ----------
    coords : (n, 2) array
        Cell centres in metres.
    weights : (n,) array
        Priority weights (mean 1); used by the weighted information term.
    pilot : (p,) int array
        Fixed pilot cells, included in every design.
    candidates : (m,) int array
        Cells eligible for selection; must not contain pilot or evaluation
        cells (the caller is responsible for the split).
    n_total : int
        Total design size (pilot plus additional cells).
    """
    coords = np.asarray(coords, dtype=float)
    weights = np.asarray(weights, dtype=float)
    pilot = np.asarray(pilot, dtype=int)
    candidates = np.asarray(candidates, dtype=int)

    n_additional = int(n_total) - pilot.size
    if n_additional < 0:
        raise ValueError("n_total is smaller than the pilot set")
    if np.intersect1d(pilot, candidates).size:
        raise ValueError("candidates must not contain pilot cells")

    chosen: list[int] = []
    current = pilot.copy()
    trace = [objective(coords, weights, current, length_scale, signal_var,
                       noise_var, alpha)]
    available = list(candidates)
    for _ in range(n_additional):
        best_gain, best_pos = -np.inf, -1
        for pos, cell in enumerate(available):
            trial = np.append(current, cell)
            value = objective(coords, weights, trial, length_scale, signal_var,
                              noise_var, alpha)
            gain = value - trace[-1]
            if gain > best_gain:          # strict '>' keeps the lowest index on ties
                best_gain, best_pos = gain, pos
        if best_pos < 0:
            raise RuntimeError("no candidate improved the objective")
        cell = available.pop(best_pos)
        chosen.append(cell)
        current = np.append(current, cell)
        trace.append(trace[-1] + best_gain)

    return DesignResult(pilot=pilot, selected=np.asarray(chosen, dtype=int),
                        objective_trace=trace)
