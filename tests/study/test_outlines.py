import math

import numpy as np
import pandas as pd
import pytest

from study import outlines


def polygon(lon, lat, diameter, stretch=1.0, points=36):
    angle = np.linspace(0, 2 * np.pi, points + 1)
    x = lon + stretch * diameter / 2 * np.cos(angle) / (111_320 * math.cos(math.radians(lat)))
    y = lat + diameter / 2 * np.sin(angle) / 111_320
    return "POLYGON ((" + ", ".join(f"{a} {b}" for a, b in zip(x, y, strict=True)) + "))"


def features(*rows):
    return pd.DataFrame(rows, columns=["rec", "wkt", "tags"])


def test_table_recovers_centre_diameter_and_height():
    row = outlines.to_table(
        features(("w7@3", polygon(4.15, 51.95, 40), [("height", "14.5 m"), ("content", "Oil")]))
    ).iloc[0]
    assert row["osm_id"] == "w7"
    assert row["diameter"] == pytest.approx(40, rel=0.01)
    assert (row["lon"], row["lat"]) == pytest.approx((4.15, 51.95), abs=1e-6)
    assert (row["height"], row["content"]) == (14.5, "oil")


def test_table_leaves_out_shapes_that_are_not_round():
    assert outlines.to_table(features(("w1@1", polygon(0, 0, 30, stretch=2), None))).empty


def test_table_leaves_out_points():
    assert outlines.to_table(features(("n1@1", "POINT (1 2)", None))).empty


def test_table_marks_water():
    table = outlines.to_table(features(("w1@1", polygon(0, 0, 30), [("content", "Water")])))
    assert table["is_water"].tolist() == [True]


@pytest.mark.parametrize(("text", "value"), [("12", 12), ("9.5m", 9.5), ("30 ft", None)])
def test_only_plain_metres_are_read(text, value):
    answer = outlines.metres(text)
    assert math.isnan(answer) if value is None else answer == value


def test_overlapping_outlines_keep_the_larger_one():
    table = outlines.to_table(
        features(
            ("w1@1", polygon(4, 52, 40), None),
            ("w2@1", polygon(4.0001, 52, 38), None),
            ("w3@1", polygon(4.001, 52, 38), None),
        )
    )
    assert outlines.drop_overlaps(table)["osm_id"].tolist() == ["w1", "w3"]


def test_a_listed_outline_is_marked_as_water():
    table = outlines.to_table(
        features(("w1@1", polygon(0, 0, 30), None), ("w2@1", polygon(1, 0, 30), None))
    )
    assert outlines.mark_water(table, ["w2"])["is_water"].tolist() == [False, True]


def test_the_listed_basins_are_water_in_the_table():
    listed = pd.read_csv(outlines.BASINS)["osm_id"]
    table = pd.read_csv("data/tanks.csv").set_index("osm_id")
    assert len(listed) == 5
    assert table.loc[listed, "is_water"].all()


def test_the_listed_basins_become_water_when_the_table_is_built():
    table = outlines.to_table(features(("w140530317@1", polygon(4, 52, 45), None)))
    assert table["is_water"].tolist() == [True]
