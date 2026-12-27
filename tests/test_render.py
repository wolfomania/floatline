import numpy as np
import pytest

from tanks import render
from tanks.frame import Frame


class FlatSensor:
    """Pixels of one metre, north up, raised points drawn 1.5 m to the west per metre."""

    def __init__(self, lon, lat):
        self.view = Frame(lon, lat, bearing=0, layover=0, size=4000, pixel=1)

    def rowcol(self, lon, lat, zs, op):
        rows, cols = self.view.to_pixel(lon, lat)
        return op(rows), op(cols - 1.5 * np.asarray(zs))


def level_ground(lon, lat):
    return np.full(np.shape(lon), 3.0)


def test_look_finds_direction_and_strength():
    bearing, layover = render.look(FlatSensor(4, 52), 4, 52, 0)
    assert bearing == pytest.approx(270, abs=0.1)
    assert layover == pytest.approx(1.5, rel=1e-3)


def test_brightness_is_relative_to_the_scene():
    levels = render.to_byte(np.array([0.0, 1e-6, 10.0, 80.0, 1e6]), floor=0, reference=10)
    assert levels[0] == 0
    assert levels[1] == 1
    assert levels[2] < levels[3] < levels[4]
    assert levels[4] == 255


def test_a_constant_noise_level_does_not_hide_the_scene():
    scene = np.random.default_rng(0).rayleigh(10, 20000)
    hidden = np.sqrt(scene**2 + 2500.0**2)
    clear = render.to_byte(scene, *render.brightness_range(scene)).astype(int)
    restored = render.to_byte(hidden, *render.brightness_range(hidden)).astype(int)
    assert np.abs(clear - restored).max() <= 1


def test_source_grid_matches_the_exact_projection():
    sensor = FlatSensor(4, 52)
    frame = Frame(4, 52, bearing=270, layover=1.5, size=512, pixel=0.5)
    grid = render.source_grid(frame, sensor, level_ground, 0, 0, 256)
    lon, lat = frame.to_world([100.5], [30.5])
    exact = render.project(sensor, lon, lat, 3.0)[:, 0]
    np.testing.assert_allclose(grid[:, 100, 30], exact, atol=0.02)
