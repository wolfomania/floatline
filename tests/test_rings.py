import numpy as np
import pytest

from tanks import rings

PIXEL = 0.25
SIZE = 721


def drawing(radius=30.0, wall=18.0, roof=7.0, layover=1.4, base=0.0, side=0.0, seed=0):
    rng = np.random.default_rng(seed)
    picture = rng.rayleigh(1.0, (SIZE, SIZE))
    angle = np.radians(np.linspace(-75, 75, 2000))
    middle = (SIZE - 1) / 2

    def draw(shift, sign, strength, inset=0.0):
        rows = middle - (base + shift + sign * (radius - inset) * np.cos(angle)) / PIXEL
        cols = middle + (side + (radius - inset) * np.sin(angle)) / PIXEL
        for step in (-1, 0, 1):
            picture[np.rint(rows).astype(int) + step, np.rint(cols).astype(int)] += strength

    draw(0, 1, 8)
    draw(layover * (wall - rings.GIRDER_DEPTH), 1, 8)
    draw(layover * wall, -1, 4)
    if roof is not None:
        draw(layover * (roof + rings.ROOF_RING), -1, 8, rings.SHELL_INSET)
    return rings.contrast(picture)


def test_wall_and_roof_heights_are_recovered():
    reading = rings.read(drawing(), radius=30, layover=1.4)
    assert reading.wall == pytest.approx(18, abs=0.5)
    assert reading.roof == pytest.approx(7, abs=0.3)


def test_a_shifted_picture_gives_the_same_heights():
    reading = rings.read(drawing(base=1.5), radius=30, layover=1.4)
    assert reading.wall == pytest.approx(18, abs=0.5)
    assert reading.roof == pytest.approx(7, abs=0.3)


def test_a_wrong_map_width_is_corrected():
    reading = rings.read(drawing(radius=30), radius=29, layover=1.4)
    assert reading.radius == pytest.approx(30, abs=0.5)
    assert reading.wall == pytest.approx(18, abs=0.5)


def test_a_rough_outline_from_the_finder_needs_the_wider_reach():
    picture = drawing(radius=30, base=2, side=5)
    reading = rings.read(picture, radius=27.5, layover=1.4, reach=rings.FOUND)
    assert reading.radius == pytest.approx(30, abs=0.5)
    assert reading.wall == pytest.approx(18, abs=0.5)
    assert reading.roof == pytest.approx(7, abs=0.5)


def test_known_wall_is_kept():
    reading = rings.read(drawing(), radius=30, layover=1.4, known_wall=18.0)
    assert (reading.wall, reading.radius) == (18.0, 30.0)
    assert reading.roof == pytest.approx(7, abs=0.3)


def test_one_size_is_settled_from_the_sure_readings():
    def reading(radius, wall, margin):
        return rings.Reading(0, 0, radius, wall, 5, margin, 1)

    readings = [reading(30, 18, 0.2), reading(31, 19, 0.2), reading(40, 30, 0.01)]
    assert rings.settle(readings) == (30.5, 18.5)
    assert rings.settle(readings[2:]) is None


def test_only_a_clear_roof_well_below_the_rim_counts():
    assert rings.read(drawing(), radius=30, layover=1.4).shows_roof
    assert not rings.read(drawing(roof=None), radius=30, layover=1.4).shows_roof


def test_clear_rings_lead_by_more_than_noise():
    noise = rings.contrast(np.random.default_rng(1).rayleigh(1.0, (SIZE, SIZE)))
    clear = rings.read(drawing(), radius=30, layover=1.4)
    unclear = rings.read(noise, radius=30, layover=1.4)
    assert clear.wall_margin > 3 * unclear.wall_margin


def test_common_shift_is_found_from_several_tanks():
    pictures = [
        drawing(radius=r, wall=w, roof=h, base=-8.5, side=3.0, seed=i)
        for i, (r, w, h) in enumerate([(20, 14, 4), (30, 18, 7), (35, 22, 15), (25, 11, 6)])
    ]
    assert rings.align(pictures, [20, 30, 35, 25])[:2] == pytest.approx((-8.5, 3.0), abs=0.5)


def test_nothing_is_read_next_to_missing_data():
    seen = np.ones((100, 100), bool)
    seen[:, 60:] = False
    hidden = rings.hide(np.ones((100, 100)), seen, 0.5)
    assert hidden[:, 52:].max() == 0
    assert hidden[:, :50].min() == 1


def test_a_dark_disk_is_placed():
    rows, cols = np.indices((401, 401))
    values = np.full(rows.shape, 90.0)
    values[np.hypot(rows - 180, cols - 210) < 24] = 40
    steps = np.arange(-20.0, 21.0)
    surface = rings.darkness(values, values > 0, 15, steps, steps, 0.5)
    up, side = np.unravel_index(surface.argmax(), surface.shape)
    assert (steps[up], steps[side]) == pytest.approx((10, 5), abs=1)


def test_volume_is_a_cylinder_without_the_walkway():
    assert rings.volume(radius=10 + rings.SHELL_INSET, height=2) == pytest.approx(628.3, abs=0.1)
