"""Gaussian-process covariance and posterior prediction (Matérn 3/2).

Provides a stationary Matérn-3/2 kernel, a Cholesky-based posterior mean and
variance, and the log-determinant information measure used by the design
criteria.
"""

from __future__ import annotations

import numpy as np

JITTER = 1e-10


def pairwise_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix between two (n, 2) coordinate arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def matern32(a: np.ndarray, b: np.ndarray, length_scale: float,
             signal_var: float) -> np.ndarray:
    """Matérn-3/2 covariance matrix, variance ``signal_var`` at zero distance."""
    if length_scale <= 0 or signal_var <= 0:
        raise ValueError("length_scale and signal_var must be positive")
    r = np.sqrt(3.0) * pairwise_distance(a, b) / float(length_scale)
    return signal_var * (1.0 + r) * np.exp(-r)


def cholesky_with_jitter(k: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor, adding a tiny jitter if needed for stability."""
    k = 0.5 * (k + k.T)
    try:
        return np.linalg.cholesky(k)
    except np.linalg.LinAlgError:
        n = k.shape[0]
        return np.linalg.cholesky(k + JITTER * np.eye(n))


def posterior_mean(mu: float, x_obs: np.ndarray, y_obs: np.ndarray,
                   x_query: np.ndarray, length_scale: float,
                   signal_var: float, noise_var: float) -> np.ndarray:
    """Posterior mean at ``x_query`` given noisy observations ``y_obs``."""
    x_obs = np.asarray(x_obs, dtype=float)
    x_query = np.asarray(x_query, dtype=float)
    k_ss = matern32(x_obs, x_obs, length_scale, signal_var)
    k_ss = k_ss + noise_var * np.eye(x_obs.shape[0])
    chol = cholesky_with_jitter(k_ss)
    resid = np.asarray(y_obs, dtype=float) - mu
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, resid))
    k_qs = matern32(x_query, x_obs, length_scale, signal_var)
    return mu + k_qs @ alpha


def posterior_variance(x_obs: np.ndarray, x_query: np.ndarray,
                       length_scale: float, signal_var: float,
                       noise_var: float) -> np.ndarray:
    """Posterior variance at ``x_query`` (diagonal only)."""
    x_obs = np.asarray(x_obs, dtype=float)
    k_ss = matern32(x_obs, x_obs, length_scale, signal_var)
    k_ss = k_ss + noise_var * np.eye(x_obs.shape[0])
    chol = cholesky_with_jitter(k_ss)
    k_qs = matern32(np.asarray(x_query, dtype=float), x_obs, length_scale, signal_var)
    v = np.linalg.solve(chol, k_qs.T)
    return np.clip(signal_var - np.sum(v * v, axis=0), 0.0, None)


def logdet_information(k_ss: np.ndarray, noise_var: float,
                       weights: np.ndarray | None = None) -> float:
    """0.5 * log det(I + sigma_n^-2 * A_S) for a covariance block ``A_S``.

    With ``weights`` the block is pre- and post-multiplied by the square root
    of the weights, which gives the priority-weighted information measure.
    """
    k_ss = np.asarray(k_ss, dtype=float)
    n = k_ss.shape[0]
    scaled = k_ss
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.shape != (n,):
            raise ValueError("weights must have shape (n,)")
        root = np.sqrt(w)
        scaled = root[:, None] * k_ss * root[None, :]
    m = np.eye(n) + scaled / float(noise_var)
    sign, logdet = np.linalg.slogdet(m)
    if sign <= 0:
        raise np.linalg.LinAlgError("information matrix is not positive definite")
    return 0.5 * float(logdet)
