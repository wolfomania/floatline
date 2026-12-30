import numpy as np
import pandas as pd
import pytest

from study import finder_check


@pytest.fixture(scope="module")
def graded():
    return finder_check.final_test()


def spots(*places):
    return pd.DataFrame(places, columns=["row", "col", "radius"]).astype(float)


def test_an_accepted_place_does_not_take_the_box_of_a_listed_tank():
    listed = spots((0, 0, 10), (100, 0, 10)).assign(counts=[True, False])
    extra = spots((0, 4, 10), (200, 0, 10))
    found = spots((0, 5, 10), (100, 0, 10), (200, 0, 10), (300, 0, 10))
    found["score"] = [0.9, 0.8, 0.7, 0.6]

    hits, kinds = finder_check.sort_boxes(listed, extra, found)

    assert hits.tolist() == [0.9]
    assert kinds.tolist() == list(finder_check.KINDS)


def test_a_tank_without_a_box_has_no_score():
    listed = spots((0, 0, 10)).assign(counts=True)
    found = spots((50, 0, 10)).assign(score=0.9)

    hits, kinds = finder_check.sort_boxes(listed, spots(), found)

    assert np.isnan(hits).all()
    assert kinds.tolist() == [finder_check.WRONG]


def test_the_stored_boxes_give_the_stored_counts_of_every_port(graded):
    stored = pd.read_csv(finder_check.RESULTS / "finder_test.csv").set_index("port")

    counts = finder_check.per_port(graded).loc[stored.index]

    assert counts["tanks"].tolist() == stored["tanks"].tolist()
    assert counts["found"].tolist() == stored["found"].tolist()
    assert counts["wrong"].tolist() == stored["wrong_boxes"].tolist()
    assert counts.sum().tolist() == [294, 278, 454]


def test_the_table_of_the_notebook_holds_the_curve_of_the_test(graded):
    table = pd.read_csv(finder_check.RESULTS / "finder_check.csv").set_index("model")
    row = table.loc["released model"].drop("searched images").astype(float)

    curve = finder_check.curve(graded)

    assert row.tolist() == pytest.approx([*curve, curve.mean()], abs=0.051)


def test_the_run_prints_the_result(capsys):
    finder_check.main()

    text = capsys.readouterr().out
    assert "found 278 of 294 = 94.6% (91.5 to 98.5)" in text
    assert "454 = 49.3 per 100 km²" in text
