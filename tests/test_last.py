import numpy as np
import pandas as pd
import pytest

from tanks import compare, last
from tanks.scoring import average_precision

RUNS = """run,tiles,rate,schedule,epochs,seed,groups,on
OLD,t,0.0001,constant,2,0,AB,1
NEW,u,0.0001,cosine,3,1,all,1
OFF,u,0.0001,cosine,3,0,AB,0
"""

PLACES = pd.DataFrame({"scene": ["a", "b"], "port": ["P", "Q"], "area_km2": [100.0, 100.0]})
VISIBLE = pd.DataFrame(
    {"scene": ["a", "b"], "row": [50.0, 50], "col": [50.0, 50], "radius": [20.0, 20]}
).assign(counts=True)
GROUPS = {"P": "A", "Q": "B"}


def finds(rows):
    return pd.DataFrame(rows, columns=["scene", "row", "col", "score"])


def test_one_model_per_group_of_each_row_that_is_on(tmp_path):
    (tmp_path / "runs.csv").write_text(RUNS)
    found = last.models(tmp_path / "runs.csv")
    assert [model.name for model in found] == ["OLD_s0_A", "OLD_s0_B", "NEW_s1_all"]
    assert found[0].tiles == "t" and found[2].epochs == 3


def test_the_cut_off_comes_from_the_other_group():
    boxes = finds([("a", 50, 50, 0.9), ("b", 50, 50, 0.4), ("b", 500, 500, 0.8)])
    first, second = last.grade(PLACES, VISIBLE, boxes, GROUPS)
    assert (first.found, first.listed_wrong) == (1, 0)
    assert (second.found, second.listed_wrong) == (1, 1)


def test_the_table_holds_each_run_and_their_difference():
    good = finds([("a", 50, 50, 0.9), ("b", 50, 50, 0.9)])
    half = finds([("a", 50, 50, 0.9), ("b", 500, 500, 0.95)])
    runs = {
        name: [last.grade(PLACES, VISIBLE, boxes, GROUPS)]
        for name, boxes in (("OLD", half), ("NEW", good))
    }
    result = last.table(runs, draws=20).set_index(["row", "kind"])
    assert result.loc[("NEW", "value"), "recall"] == 100
    assert result.loc[("NEW - OLD", "difference"), "recall"] == 50
    assert np.isfinite(result.loc[("NEW - OLD", "low"), "found_mean"])


def test_runs_over_different_ports_are_refused():
    one = last.grade(PLACES, VISIBLE, finds([("a", 50, 50, 0.9)]), GROUPS)
    with pytest.raises(ValueError):
        last.table({"a": [one], "b": [one[:1]]}, draws=2)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_fast_values_equal_the_usual_ones(seed):
    rng = np.random.default_rng(seed)
    scenes = list("abcdef")
    places = pd.DataFrame({"scene": scenes, "port": list("PPQRST"), "area_km2": 3.0})
    spots = np.arange(1, 9) * 100.0
    visible = pd.DataFrame(
        [(scene, spot, 50.0, 20.0, True) for scene in scenes for spot in spots],
        columns=["scene", "row", "col", "radius", "counts"],
    )
    boxes = finds(
        [
            (scene, spot + rng.choice([0.0, 40.0]), 50, rng.integers(1, 20) / 20)
            for scene in scenes
            for spot in spots
        ]
    )
    groups = dict.fromkeys("PQ", "A") | dict.fromkeys("RST", "B")
    ports = last.grade(places, visible, boxes, groups)
    usual = compare.by_port(places, visible, boxes)
    for pick in ([0, 1, 2, 3, 4], [0, 0, 4, 4, 2], [3, 3, 3, 3, 3]):
        hits = np.concatenate([usual[i].hits for i in pick])
        wrong = np.concatenate([usual[i].wrong for i in pick])
        shares = compare.shares([usual[i] for i in pick])
        values = dict(zip(last.METRICS, last.measured([ports[i] for i in pick]), strict=True))
        assert [values[f"found_{b}"] for b in compare.BUDGETS] == pytest.approx(100 * shares[:3])
        assert values["found_20_100"] == pytest.approx(100 * shares[3])
        assert values["ap"] == pytest.approx(100 * average_precision(hits, wrong))
