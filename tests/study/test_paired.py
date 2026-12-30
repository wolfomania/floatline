import numpy as np
import pandas as pd
import pytest

from study import paired
from tanks import compare

PORTS = ["A", "B", "C", "D"]
PLACES = pd.DataFrame(
    {"scene": [p.lower() for p in PORTS] + ["e"], "port": PORTS + ["E"], "area_km2": [1.0] * 5}
)
VISIBLE = pd.DataFrame(
    [(p.lower(), 100, col, 20, True) for p in PORTS for col in (100, 300)],
    columns=["scene", "row", "col", "radius", "counts"],
)


def finds(*rows):
    return pd.DataFrame(rows, columns=["scene", "row", "col", "score"])


HALF = finds(*[(p.lower(), 100, 100, 0.9) for p in PORTS])
ALL = finds(*[(p.lower(), 100, col, 0.9) for p in PORTS for col in (100, 300)])


def test_the_table_has_each_budget_and_the_range():
    table = paired.compare(PLACES, VISIBLE, HALF, ALL, draws=50)
    assert table.index.tolist() == ["20", "50", "100", "20-100"]
    assert table["first"].tolist() == [0.5] * 4
    assert table["second"].tolist() == [1.0] * 4
    assert table["difference"].tolist() == [0.5] * 4
    assert table["low"].tolist() == [0.5] * 4
    assert table["high"].tolist() == [0.5] * 4


def test_the_same_recipe_twice_has_no_difference():
    mixed = finds(("a", 100, 100, 0.9), ("b", 100, 300, 0.8), ("e", 500, 500, 0.85))
    table = paired.compare(PLACES, VISIBLE, mixed, mixed, draws=50)
    assert (table[["difference", "low", "high"]] == 0).all().all()


def test_an_image_without_tanks_counts_its_area_and_wrong_boxes():
    places = PLACES.assign(area_km2=[20.0] * 5)
    noisy = pd.concat([ALL, finds(*[("e", 500, 500, 0.95)] * 21)])
    table = paired.compare(places, VISIBLE, noisy, ALL, draws=50)
    assert table.loc["20", "first"] == 0
    assert table.loc["50", "first"] == 1


def test_one_threshold_serves_the_whole_pool():
    places = PLACES.assign(area_km2=[5.0] * 5)
    noisy = pd.concat(
        [
            finds(("a", 100, 100, 0.3), ("b", 100, 100, 0.9)),
            finds(*[("c", 500, 500, 0.5)] * 6),
        ]
    )
    table = paired.compare(places, VISIBLE, noisy, ALL, draws=50)
    assert table.loc["20", "first"] == pytest.approx(1 / 8)


def test_the_interval_is_wide_when_ports_disagree():
    some = finds(("a", 100, 100, 0.9), ("a", 100, 300, 0.9))
    table = paired.compare(PLACES, VISIBLE, finds(), some, draws=500)
    row = table.loc["20"]
    assert row["low"] < row["difference"] < row["high"]


def test_images_of_one_port_are_drawn_together():
    places = PLACES.assign(port=["A", "A", "B", "B", "B"])
    graded = compare.by_port(places, VISIBLE, ALL)
    assert [len(port.hits) for port in graded] == [4, 4]
    assert [port.area_km2 for port in graded] == [2.0, 3.0]


def test_the_result_does_not_change_between_runs():
    some = finds(("a", 100, 100, 0.9), ("b", 100, 300, 0.9))
    first, second = (paired.compare(PLACES, VISIBLE, HALF, some, draws=100) for _ in range(2))
    pd.testing.assert_frame_equal(first, second)


def test_one_port_cannot_be_resampled():
    with pytest.raises(ValueError):
        paired.compare(PLACES[:1], VISIBLE, HALF, ALL)


def test_finds_on_an_image_outside_the_pool_are_an_error():
    with pytest.raises(ValueError, match="zz"):
        paired.compare(PLACES, VISIBLE, finds(("zz", 1, 1, 0.5)), ALL)


def test_a_draw_without_counted_tanks_is_left_out():
    places = PLACES.iloc[[0, 4]]
    table = paired.compare(places, VISIBLE, HALF[:1], ALL[:2], draws=100)
    assert np.isfinite(table.to_numpy()).all()


def test_a_list_of_recipes_is_compared_as_the_average_of_their_shares():
    table = paired.compare(PLACES, VISIBLE, [HALF, ALL], ALL, draws=50)
    assert table["first"].tolist() == [0.75] * 4
    assert table["difference"].tolist() == [0.25] * 4
    assert table["low"].tolist() == [0.25] * 4
    assert table["high"].tolist() == [0.25] * 4


def test_two_lists_give_the_average_difference_with_all_recipes_resampled_together():
    table = paired.compare(PLACES, VISIBLE, [HALF, HALF], [ALL, HALF], draws=50)
    assert table["second"].tolist() == [0.75] * 4
    assert table["difference"].tolist() == [0.25] * 4
    assert table["low"].tolist() == [0.25] * 4
    assert table["high"].tolist() == [0.25] * 4
