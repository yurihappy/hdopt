import numpy as np
import pytest

from hdopt import (a_optimal_greedy, greedy_hybrid, nearest_neighbour,
                   pivot_distance_weights, split_cells, uniform_random)


@pytest.fixture()
def setup():
    yy, xx = np.mgrid[0:8, 0:8]
    coords = np.column_stack([xx.ravel() * 2.0, yy.ravel() * 2.0]).astype(float)
    weights = pivot_distance_weights(coords, pivot="top_left")
    split = split_cells(coords.shape[0], pilot_size=5, holdout_frac=0.2, seed=11)
    return coords, weights, split


def test_design_size_and_membership(setup):
    coords, weights, split = setup
    result = greedy_hybrid(coords, weights, split["pilot"], split["candidates"], 15,
                           6.0, 0.05, 0.002, alpha=0.5)
    total = result.total
    assert total.size == 15
    assert set(split["pilot"]).issubset(set(total.tolist()))
    assert set(result.selected.tolist()).issubset(set(split["candidates"].tolist()))
    assert len(set(total.tolist())) == 15


def test_design_is_deterministic(setup):
    coords, weights, split = setup
    a = greedy_hybrid(coords, weights, split["pilot"], split["candidates"], 15,
                      6.0, 0.05, 0.002, alpha=0.5)
    b = greedy_hybrid(coords, weights, split["pilot"], split["candidates"], 15,
                      6.0, 0.05, 0.002, alpha=0.5)
    assert np.array_equal(a.selected, b.selected)


def test_objective_trace_is_non_decreasing(setup):
    coords, weights, split = setup
    result = greedy_hybrid(coords, weights, split["pilot"], split["candidates"], 15,
                           6.0, 0.05, 0.002, alpha=0.5)
    trace = np.asarray(result.objective_trace)
    assert np.all(np.diff(trace) >= -1e-12)


def test_no_holdout_leakage(setup):
    coords, weights, split = setup
    result = greedy_hybrid(coords, weights, split["pilot"], split["candidates"], 15,
                           6.0, 0.05, 0.002, alpha=0.5)
    assert np.intersect1d(result.total, split["holdout"]).size == 0


def test_baselines_return_expected_sizes(setup):
    coords, weights, split = setup
    aopt = a_optimal_greedy(coords, split["pilot"], split["candidates"], 15, 6.0, 0.05, 0.002)
    uni = uniform_random(split["candidates"], split["pilot"], 15, np.random.default_rng(3))
    nn = nearest_neighbour(coords, split["pilot"], split["candidates"], 15, (0.0, 0.0))
    for res in (aopt, uni, nn):
        assert res.total.size == 15
        assert len(set(res.total.tolist())) == 15
