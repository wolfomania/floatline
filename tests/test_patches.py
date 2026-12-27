import numpy as np
import pytest

from tanks import patches
from tanks.frame import Frame


class Sensor:
    """One-metre pixels, north up, raised points drawn 1.5 m to the west per metre."""

    def __init__(self):
        self.view = Frame(4, 52, bearing=0, layover=0, size=400, pixel=1)

    def rowcol(self, lon, lat, zs, op):
        rows, cols = self.view.to_pixel(lon, lat)
        return op(rows), op(cols - 1.5 * np.asarray(zs))


class Picture:
    shape = (400, 400)

    def __init__(self, pixels):
        self.pixels = pixels

    def read(self, band, window, out_shape, resampling):
        row, col = int(window.row_off), int(window.col_off)
        return self.pixels[row : row + int(window.height), col : col + int(window.width)]


def test_patch_puts_raised_points_above_the_centre():
    pixels = np.ones((400, 400), "float32")
    pixels[199:202, 184:187] = 100
    patch, layover = patches.patch(Picture(pixels), Sensor(), 4, 52, 0.0, size=201, pixel=0.5)
    row, col = np.unravel_index(patch.argmax(), patch.shape)
    height = (100 - row) * 0.5 / layover
    assert layover == pytest.approx(1.5, rel=1e-3)
    assert height == pytest.approx(10, abs=0.7)
    assert col == pytest.approx(100, abs=3)
