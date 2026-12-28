import numpy as np
import pandas as pd
import pytest

from tanks import score


def truth(*rows):
    return pd.DataFrame(rows, columns=["row", "col", "radius", "counts"])


def found(*rows):
    return pd.DataFrame(rows, columns=["row", "col", "score"])


def test_a_find_near_the_centre_is_a_hit():
    hits, wrong = score.match(truth((100, 100, 20, True)), found((104, 97, 0.9)))
    assert hits.tolist() == [0.9]
    assert wrong.size == 0


def test_a_find_far_from_every_tank_is_wrong():
    hits, wrong = score.match(truth((100, 100, 20, True)), found((300, 300, 0.8)))
    assert np.isnan(hits).all()
    assert wrong.tolist() == [0.8]


def test_a_second_find_on_the_same_tank_is_wrong():
    tanks = truth((100, 100, 20, True))
    hits, wrong = score.match(tanks, found((100, 100, 0.9), (105, 100, 0.6)))
    assert hits.tolist() == [0.9]
    assert wrong.tolist() == [0.6]


def test_small_or_water_tanks_neither_help_nor_hurt():
    tanks = truth((100, 100, 20, True), (200, 200, 10, False))
    hits, wrong = score.match(tanks, found((200, 200, 0.7)))
    assert np.isnan(hits).tolist() == [True]
    assert wrong.size == 0


def test_share_found_at_a_wrong_box_budget():
    hits = np.array([0.9, 0.8, 0.3, np.nan])
    wrong = np.array([0.85, 0.5, 0.4])
    assert score.found_at(hits, wrong, area_km2=100, budget=1) == pytest.approx(0.5)
    assert score.found_at(hits, wrong, area_km2=100, budget=3) == pytest.approx(0.75)


def test_share_found_when_nothing_is_wrong():
    assert score.found_at(np.array([0.2, np.nan]), np.empty(0), 10, 1) == pytest.approx(0.5)


def test_recall_pools_all_images():
    places = pd.DataFrame({"scene": ["a", "b"], "port": ["x", "y"], "area_km2": [50.0, 50.0]})
    visible = truth((100, 100, 20, True), (100, 100, 20, True)).assign(scene=["a", "b"])
    finds = found((100, 100, 0.9), (300, 300, 0.8), (100, 100, 0.7)).assign(scene=["a", "a", "b"])
    graded = score.grade(places, visible, finds)
    assert score.recall(graded, budget=0) == 0.5
    assert score.recall(graded, budget=1) == 1.0


def test_a_threshold_from_one_set_counts_finds_in_another():
    places = pd.DataFrame({"scene": ["a"], "port": ["x"], "area_km2": [100.0]})
    visible = truth((100, 100, 20, True), (200, 200, 20, True)).assign(scene="a")
    finds = found((100, 100, 0.9), (300, 300, 0.8), (400, 400, 0.6), (200, 200, 0.5)).assign(
        scene="a"
    )
    graded = score.grade(places, visible, finds)
    limit = score.threshold(graded, budget=1)
    counted = score.at_threshold(graded, limit).iloc[0]
    assert limit == 0.6
    assert (counted["tanks"], counted["found"], counted["wrong"]) == (2, 1, 1)


def test_a_curve_gives_the_share_at_every_budget():
    hits = np.array([0.9, 0.8, 0.3, np.nan])
    wrong = np.array([0.4, 0.85, 0.5])
    shares = score.curve(hits, wrong, 100, [0, 1, 3, 4])
    assert shares.tolist() == pytest.approx([0.25, 0.5, 0.75, 0.75])
