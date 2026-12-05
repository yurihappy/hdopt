"""Synthetic data generator and the tile reference rule.

The reference value of a cell is defined as

    labelled pixel count / tile area

with ``tile area = 224 x 224 = 50,176`` pixels.  The denominator is the whole
tile, not the number of vegetation or otherwise valid pixels; the normalisation
therefore does not change when a tile contains background or invalid pixels.

The functions below make the rule executable and testable.  They use only
synthetic masks and synthetic severity fields; no field imagery is included.
"""

from __future__ import annotations

import numpy as np

TILE = 224
TILE_AREA = TILE * TILE          # 50,176


def tile_class_fraction(mask: np.ndarray, class_id: int = 1) -> float:
    """Fraction of a 224 x 224 tile assigned to ``class_id``.

    Raises
    ------
    ValueError
        If the tile is not exactly 224 x 224 pixels.
    """
    mask = np.asarray(mask)
    if mask.shape != (TILE, TILE):
        raise ValueError(
            f"expected a {TILE}x{TILE} tile, got shape {mask.shape}; "
            "the denominator is the area of the whole tile"
        )
    return float(np.count_nonzero(mask == class_id) / TILE_AREA)


def make_synthetic_tile(count: int, class_id: int = 1, seed: int = 0) -> np.ndarray:
    """Return a 224 x 224 mask containing exactly ``count`` cells of ``class_id``."""
    if not 0 <= count <= TILE_AREA:
        raise ValueError(f"count must lie between 0 and {TILE_AREA}")
    rng = np.random.default_rng(seed)
    flat = np.zeros(TILE_AREA, dtype=np.uint8)
    flat[:count] = class_id
    rng.shuffle(flat)
    return flat.reshape(TILE, TILE)


def make_synthetic_field(n_rows: int = 12, n_cols: int = 12, seed: int = 0,
                         cell_size_m: float = 2.0, n_hotspots: int = 4,
                         length_scale_m: float = 6.0) -> dict:
    """Smooth synthetic severity field on a rectangular grid of tiles.

    The severity surface combines a stationary Gaussian field with a few
    Gaussian hotspots.  Cell counts are rounded to integers and the returned
    severity is recomputed as ``count / 50,176`` so that the value used by the
    design code is exactly the tile rule above.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n_rows, 0:n_cols]
    coords = np.column_stack([xx.ravel() * cell_size_m, yy.ravel() * cell_size_m]).astype(float)

    field = np.zeros(coords.shape[0])
    for _ in range(6):
        fx, fy = rng.normal(0, 1, 2) / (length_scale_m / cell_size_m)
        phase = rng.uniform(0, 2 * np.pi)
        field += np.cos(fx * coords[:, 0] + fy * coords[:, 1] + phase) / 6.0

    for _ in range(n_hotspots):
        cx = rng.uniform(coords[:, 0].min(), coords[:, 0].max())
        cy = rng.uniform(coords[:, 1].min(), coords[:, 1].max())
        d2 = (coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2
        field += 0.9 * np.exp(-d2 / (2 * (1.5 * cell_size_m) ** 2))

    field = (field - field.min()) / (field.max() - field.min())
    severity = 0.05 + 0.55 * field
    counts = np.clip(np.rint(severity * TILE_AREA), 0, TILE_AREA).astype(int)
    severity_exact = counts / TILE_AREA

    return {
        "coords": coords,
        "counts": counts,
        "severity": severity_exact,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "cell_size_m": cell_size_m,
    }


def split_cells(n: int, pilot_size: int, holdout_frac: float = 0.2,
                seed: int = 20260101) -> dict:
    """Deterministic pilot / candidate / hold-out split of cell indices."""
    if pilot_size <= 0 or not 0 < holdout_frac < 1:
        raise ValueError("invalid split parameters")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_hold = int(round(holdout_frac * n))
    pilot = np.sort(perm[:pilot_size])
    holdout = np.sort(perm[pilot_size:pilot_size + n_hold])
    candidates = np.sort(perm[pilot_size + n_hold:])
    if np.intersect1d(pilot, holdout).size or np.intersect1d(candidates, holdout).size:
        raise RuntimeError("split is not disjoint")
    return {"pilot": pilot, "holdout": holdout, "candidates": candidates}
