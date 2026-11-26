import numpy as np
import pytest

from hdopt import TILE, TILE_AREA, make_synthetic_tile, tile_class_fraction


def test_tile_area_is_50176():
    assert TILE == 224
    assert TILE_AREA == 224 * 224 == 50176


def test_fraction_uses_whole_tile_denominator():
    mask = make_synthetic_tile(1000, class_id=1, seed=1)
    assert np.count_nonzero(mask == 1) == 1000
    assert tile_class_fraction(mask) == pytest.approx(1000 / 50176)


def test_denominator_does_not_depend_on_valid_pixels():
    """Background/invalid pixels must not change the normalisation."""
    mask = make_synthetic_tile(1000, class_id=1, seed=2)
    mask[:, :100] = 0                      # 100 columns of invalid/background
    count = int(np.count_nonzero(mask == 1))
    valid = int(np.count_nonzero(mask != 0))
    got = tile_class_fraction(mask)
    assert 0 < count < 1000                # blanking removed part of the class
    assert got == pytest.approx(count / 50176)
    assert got != pytest.approx(count / valid)


def test_65536_is_not_the_tile_denominator():
    """65,536 belongs to a 256 x 256 tile and would cap a 224 tile at 0.766."""
    assert 50176 / 65536 == pytest.approx(0.765625)
    mask = make_synthetic_tile(50176, class_id=1, seed=3)
    assert tile_class_fraction(mask) == pytest.approx(1.0)


def test_rejects_wrong_tile_size():
    with pytest.raises(ValueError):
        tile_class_fraction(np.zeros((256, 256), dtype=np.uint8))
