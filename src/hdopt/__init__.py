"""hdopt: a compact reference implementation of geometry-weighted hybrid
D-optimal sampling on a grid of UAV-derived reference cells.
"""

from .baselines import (a_optimal_greedy, nearest_neighbour, uniform_random)
from .design import DesignResult, greedy_hybrid, objective
from .geometry import pivot_cell, pivot_distance_weights
from .gp import (logdet_information, matern32, posterior_mean,
                 posterior_variance)
from .metrics import (direct_coverage, hotspot_recall,
                      hotspot_recall_within, top_fraction_indices,
                      weighted_rmse)
from .synthetic import (TILE, TILE_AREA, make_synthetic_field,
                        make_synthetic_tile, split_cells, tile_class_fraction)

__all__ = [
    "DesignResult", "greedy_hybrid", "objective", "pivot_cell",
    "pivot_distance_weights",
    "a_optimal_greedy", "uniform_random", "nearest_neighbour",
    "matern32", "posterior_mean", "posterior_variance", "logdet_information",
    "weighted_rmse", "hotspot_recall", "hotspot_recall_within",
    "top_fraction_indices", "direct_coverage",
    "TILE", "TILE_AREA", "tile_class_fraction", "make_synthetic_tile",
    "make_synthetic_field", "split_cells",
]
__version__ = "0.1.0"
