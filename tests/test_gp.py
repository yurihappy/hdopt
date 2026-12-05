import numpy as np
import pytest

from hdopt import (logdet_information, matern32, posterior_mean,
                   posterior_variance)


@pytest.fixture()
def points():
    rng = np.random.default_rng(0)
    return rng.uniform(0, 20, size=(12, 2))


def test_kernel_diagonal_equals_signal_variance(points):
    k = matern32(points, points, length_scale=5.0, signal_var=0.3)
    assert np.allclose(np.diag(k), 0.3)
    assert np.allclose(k, k.T)


def test_posterior_interpolates_observations(points):
    rng = np.random.default_rng(1)
    y = rng.normal(size=points.shape[0])
    pred = posterior_mean(0.0, points, y, points, 5.0, 0.5, 1e-8)
    assert np.allclose(pred, y, atol=1e-4)


def test_posterior_variance_is_smaller_at_observed_points(points):
    var = posterior_variance(points, points, 5.0, 0.5, 0.05)
    assert (var <= 0.5 + 1e-9).all()
    assert (var >= 0).all()


def test_information_increases_with_set_size(points):
    k_small = matern32(points[:4], points[:4], 5.0, 0.5)
    k_big = matern32(points[:8], points[:8], 5.0, 0.5)
    assert logdet_information(k_big, 0.05) > logdet_information(k_small, 0.05)


def test_weighted_information_matches_manual_formula(points):
    k = matern32(points[:5], points[:5], 5.0, 0.5)
    w = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    noise = 0.05
    root = np.sqrt(w)
    manual = 0.5 * np.linalg.slogdet(np.eye(5) + (root[:, None] * k * root[None, :]) / noise)[1]
    assert logdet_information(k, noise, weights=w) == pytest.approx(manual)
