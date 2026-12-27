import numpy as np
import pytest

from tanks import laser


def tank(ground=2.0, rim=20.0, roof=9.0, radius=20.0, cone=0.0):
    yy, xx = np.mgrid[-40:40.5:0.5, -40:40.5:0.5]
    gap = np.hypot(yy, xx)
    height = np.full(gap.shape, ground)
    height[gap <= radius] = rim
    inside = gap < radius - 1
    height[inside] = roof + cone * (1 - gap[inside] / radius)
    return height


def test_open_tank_gives_ground_rim_and_roof():
    reading = laser.read_tank(tank(), radius=20)
    assert reading["ground"] == pytest.approx(2, abs=0.1)
    assert reading["wall"] == pytest.approx(18, abs=0.1)
    assert reading["roof"] == pytest.approx(7, abs=0.1)
    assert reading["is_floating"]


def test_cone_roof_is_not_floating():
    reading = laser.read_tank(tank(roof=20, cone=3), radius=20)
    assert not reading["is_floating"]


def test_thin_wall_with_gaps_is_still_read():
    surface = tank()
    surface[:, 60:66] = np.minimum(surface[:, 60:66], 9)
    assert laser.read_tank(surface, radius=20)["wall"] == pytest.approx(18, abs=0.1)


def test_missing_cells_are_ignored():
    surface = tank()
    surface[::7, ::5] = np.nan
    assert laser.read_tank(surface, radius=20)["roof"] == pytest.approx(7, abs=0.1)
