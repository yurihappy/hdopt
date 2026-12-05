import numpy as np
import pytest

from hdopt import (direct_coverage, hotspot_recall, hotspot_recall_within,
                   top_fraction_indices, weighted_rmse)


def test_weighted_rmse_reduces_to_rmse_with_equal_weights():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.1, 1.9, 3.2, 3.8])
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    assert weighted_rmse(y, pred, np.ones(4)) == pytest.approx(rmse)


def test_weighted_rmse_respects_weights():
    y = np.array([0.0, 0.0])
    pred = np.array([1.0, 0.0])
    one = weighted_rmse(y, pred, np.array([1.0, 1.0]))
    three = weighted_rmse(y, pred, np.array([3.0, 1.0]))
    assert one == pytest.approx(np.sqrt(0.5))
    assert three == pytest.approx(np.sqrt(0.75))


def test_top_fraction_size_and_order():
    values = np.arange(10, dtype=float)
    idx = top_fraction_indices(values, frac=0.2)
    assert idx.tolist() == [8, 9]


def test_hotspot_recall_hand_example():
    ref = np.arange(10, dtype=float)                  # hotspot indices (top 20 %) = {8, 9}
    same = np.arange(10, dtype=float)
    assert hotspot_recall(same, ref, frac=0.2) == pytest.approx(1.0)

    # highest values placed at the hotspot indices -> perfect overlap
    aligned = np.zeros(10, dtype=float)
    aligned[[8, 9]] = [9.0, 8.0]
    assert hotspot_recall(aligned, ref, frac=0.2) == pytest.approx(1.0)

    # highest values placed away from the hotspot indices -> no overlap
    shifted = np.zeros(10, dtype=float)
    shifted[[0, 1]] = [9.0, 8.0]
    assert hotspot_recall(shifted, ref, frac=0.2) == pytest.approx(0.0)


def test_hotspot_recall_is_symmetric_in_top_sets():
    a = np.array([5, 4, 3, 2, 1, 0], dtype=float)
    b = np.array([5, 4, 0, 1, 2, 3], dtype=float)
    assert hotspot_recall(a, b, frac=1 / 3) == pytest.approx(hotspot_recall(b, a, frac=1 / 3))


def test_holdout_recall_only_uses_masked_cells():
    ref = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    pred = np.array([0, 0, 0, 0, 9, 8], dtype=float)
    mask = np.array([False, False, True, True, True, True])
    # inside the mask: ref = [2,3,4,5] -> top 50 % = {4,5}; pred = [0,0,9,8] -> {9,8}
    assert hotspot_recall_within(pred, ref, mask, frac=0.5) == pytest.approx(1.0)


def test_direct_coverage_counts_selected_hotspots():
    ref = np.arange(10, dtype=float)                  # hotspots = {8, 9}
    selected = np.array([0, 8, 3])
    assert direct_coverage(selected, ref, frac=0.2) == pytest.approx(0.5)
