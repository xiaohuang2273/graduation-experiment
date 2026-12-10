import numpy as np
import pytest

from exp_sim.cloudsen_data import terrain_fractions


def test_terrain_fractions_exclude_padding_and_nodata() -> None:
    occurrence = np.zeros((512, 512), dtype=np.int16)
    land_cover = np.full((512, 512), 10, dtype=np.int16)
    occurrence[1:510, 1:510:2] = 70
    land_cover[1:510, 1:256] = 60
    occurrence[0] = 100
    land_cover[0] = 60
    water, bare = terrain_fractions(occurrence, land_cover)
    assert water == pytest.approx(255 / 509)
    assert bare == pytest.approx(255 / 509)


def test_terrain_fractions_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        terrain_fractions(np.zeros((512, 512)), np.zeros((511, 512)))
