import numpy as np
import pytest

from tanks import frame


def make(bearing=0.0, layover=1.4):
    return frame.Frame(lon=4.15, lat=51.95, bearing=bearing, layover=layover, size=2000, pixel=0.5)


def test_centre_maps_to_the_middle():
    row, col = make().to_pixel(4.15, 51.95)
    assert (row, col) == pytest.approx((1000, 1000))


@pytest.mark.parametrize("bearing", [0, 37, 180, 291.5])
def test_pixel_and_world_round_trip(bearing):
    view = make(bearing)
    rows, cols = np.array([10.0, 900.0, 1999.0]), np.array([1500.0, 3.0, 777.0])
    lon, lat = view.to_world(rows, cols)
    back = view.to_pixel(lon, lat)
    np.testing.assert_allclose(back, [rows, cols], atol=1e-4)


def test_satellite_direction_points_up():
    east_of_centre = (4.15 + 100 / (111_320 * np.cos(np.radians(51.95))), 51.95)
    row, col = make(bearing=90).to_pixel(*east_of_centre)
    assert row == pytest.approx(800, abs=1)
    assert col == pytest.approx(1000, abs=1)


def test_box_covers_base_and_raised_rim():
    view = make(layover=1.5)
    left, top, right, bottom = view.box(4.15, 51.95, diameter=40, height=10)
    assert (left, right) == pytest.approx((960, 1040))
    assert bottom == pytest.approx(1040)
    assert top == pytest.approx(960 - 10 * 1.5 / 0.5)


def test_box_keeps_the_base_when_height_is_zero():
    assert make().box(4.15, 51.95, 40, 0) == pytest.approx((960, 960, 1040, 1040))
