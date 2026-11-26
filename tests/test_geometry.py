import numpy as np
import pytest

from hdopt import pivot_cell, pivot_distance_weights


@pytest.fixture()
def grid():
    yy, xx = np.mgrid[0:6, 0:8]
    return np.column_stack([xx.ravel() * 2.0, yy.ravel() * 2.0]).astype(float)


def test_weights_have_mean_one(grid):
    for pivot in ("top_left", "bottom_right"):
        w = pivot_distance_weights(grid, pivot=pivot)
        assert w.mean() == pytest.approx(1.0)
        assert (w > 0).all()


def test_weights_increase_with_distance_from_pivot(grid):
    w = pivot_distance_weights(grid, pivot="top_left")
    origin = grid[pivot_cell(grid, "top_left")]
    dist = np.hypot(grid[:, 0] - origin[0], grid[:, 1] - origin[1])
    order = np.argsort(dist, kind="stable")
    assert np.all(np.diff(w[order]) >= -1e-12)
    assert w[order[0]] == w.min()
    assert w[order[-1]] == w.max()


def test_pivot_cell_is_a_cell_with_the_minimum_weight(grid):
    idx = pivot_cell(grid, "top_left")
    assert idx == 0
    w = pivot_distance_weights(grid, pivot="top_left")
    # d_bar equals mean(d), so w = (1 + d/d_bar) / 2 and the pivot gets exactly 1/2
    assert w[idx] == pytest.approx(0.5)
    assert w[idx] == w.min()


def test_pivots_point_to_opposite_corners(grid):
    tl = pivot_distance_weights(grid, pivot="top_left")
    br = pivot_distance_weights(grid, pivot="bottom_right")
    assert np.argmax(tl) == np.argmin(br)
    assert np.argmin(tl) == np.argmax(br)


def test_weights_must_be_computed_on_the_full_grid(grid):
    """Computing on a subset changes d_bar and the normalisation constant."""
    full = pivot_distance_weights(grid, pivot="top_left")
    part = pivot_distance_weights(grid[::2], pivot="top_left")
    assert not np.allclose(full[::2], part)


def test_invalid_pivot_raises(grid):
    with pytest.raises(ValueError):
        pivot_distance_weights(grid, pivot="middle")
