import numpy as np
import pandas as pd
import pytest

from study import exam
from tanks import compare

SCENES = """scene,port,satellite,role
a,A,ICEYE,test
b,B,ICEYE,test
c,C,ICEYE,test
d,D,ICEYE,test
"""
PLACES = """scene,port,role,area_km2,up,side,strength
a,A,test,4,0,0,0.9
b,B,test,4,0,0,0.9
"""
VISIBLE = """scene,osm_id,row,col,radius,counts
a,w1,500,500,30,True
a,w2,500,900,30,False
a,w3,500,1300,15,False
b,w4,500,500,24,True
b,w5,900,900,30,True
"""
TANKS = """osm_id,diameter,is_water
w1,30,False
w2,30,False
w3,15,False
w4,24,False
w5,30,False
"""


def box(scene, row, col, radius, score):
    return (scene, col - radius, row - 2 * radius, col + radius, row + radius, score)


def write_boxes(path, rows):
    columns = ["scene", "left", "top", "right", "bottom", "score"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


@pytest.fixture
def project(tmp_path, monkeypatch):
    data, cache = tmp_path / "data", tmp_path / "cache"
    data.mkdir()
    cache.mkdir()
    for name, text in (("scenes", SCENES), ("places", PLACES), ("visible", VISIBLE)):
        (data / f"{name}.csv").write_text(text)
    (data / "tanks.csv").write_text(TANKS)
    (data / "label_errors.csv").write_text("scene,osm_id\na,w2\n")
    (data / "left_out.csv").write_text("scene,reason\nc,readers\n")
    for seed in ("s0", "s1", "s2"):
        write_boxes(
            cache / f"finds_{seed}_test.csv",
            [
                box("a", 500, 500, 30, 0.9),
                box("a", 500, 900, 30, 0.8),
                box("a", 1500, 1500, 30, 0.95),
                box("a", 500, 505, 30, 0.6),
                box("b", 500, 500, 24, 0.9),
            ],
        )
    ring = [("a", 1500, 1500, 28, 2.0), ("a", 100, 100, 20, 1.0), ("b", 900, 900, 30, 3.0)]
    pd.DataFrame(ring, columns=["scene", "row", "col", "radius", "score"]).to_csv(
        cache / "finds_simple_test.csv", index=False
    )
    monkeypatch.setattr(exam, "DATA", data)
    monkeypatch.setattr(exam, "CACHE", cache)
    monkeypatch.setattr(exam, "ROOT", tmp_path)
    monkeypatch.setattr(exam, "RESULT", tmp_path / "experiments" / "exam" / "result.json")
    return tmp_path


def found_in(project):
    places, visible = exam.tables(["test"])
    found = exam.methods(places, ["s0", "s1", "s2"], None, project / "work", project / "cache")
    return places, visible, found


def test_role_test_needs_the_flag(project):
    with pytest.raises(SystemExit, match="--exam"):
        exam.guard(["test"], False)
    exam.guard(["test"], True)
    exam.guard(["tune", "check"], False)


def test_role_test_is_refused_once_a_result_exists(project):
    exam.RESULT.parent.mkdir(parents=True)
    exam.RESULT.write_text("{}")
    with pytest.raises(SystemExit, match="result already"):
        exam.guard(["test"], True)


def test_the_command_needs_the_flag_and_takes_no_fold_for_the_test(project):
    seeds = ["--seeds", "s0", "s1", "s2"]
    with pytest.raises(SystemExit, match="--exam"):
        exam.main(seeds)
    with pytest.raises(SystemExit):
        exam.main([*seeds, "--exam", "--fold", "0"])
    assert not exam.RESULT.exists()


def test_the_images_left_out_are_counted_by_cause(project):
    assert exam.left_out(["test"]) == {
        "of": 4,
        "used": 2,
        "without_certain_alignment": 1,
        "left_out_by_readers": 1,
    }


def test_every_method_needs_finds_on_every_image(project):
    path = project / "cache" / "finds_simple_test.csv"
    pd.read_csv(path).query("scene == 'a'").to_csv(path, index=False)
    with pytest.raises(SystemExit, match="ring search has no finds on b"):
        found_in(project)


def test_a_rejected_tank_is_neutral_first_and_counted_second(project):
    places, visible, found = found_in(project)
    sets = exam.both_sets(places, visible, found)
    checked = sets["after_label_check"]["methods"]["finder"]
    mapped = sets["all_mapped"]["methods"]["finder"]
    assert (checked["tanks"], mapped["tanks"]) == (3, 4)
    assert checked["tanks_20_30_m"]["tanks"] == 1
    difference = sets["after_label_check"]["finder_minus_ring_search"]["100"]
    assert difference["difference"] == pytest.approx(
        difference["finder"] - difference["ring search"], abs=0.1
    )


def test_a_port_without_counted_tanks_has_no_share():
    empty = compare.Port(np.empty(0), np.empty(0), 25.0)
    assert exam.shares(empty) == {"tanks": 0} | dict.fromkeys(exam.FOUND)


def test_a_reader_who_accepts_empty_places_is_refused():
    table = pd.DataFrame({"kind": ["tank", "empty"], "a": ["yes", "yes"], "b": ["yes", "no"]})
    with pytest.raises(SystemExit, match="empty places"):
        exam.judge(table.assign(group=-1), ["a", "b"])


def test_a_box_both_readers_call_a_tank_is_real():
    rows = [("tank", -1, "yes", "yes"), ("empty", -1, "no", "no"), ("box", 4, "yes", "yes")]
    rows.append(("box", 5, "yes", "no"))
    table = pd.DataFrame(rows, columns=["kind", "group", "a", "b"])
    real, summary = exam.judge(table, ["a", "b"])
    assert real == {4}
    assert summary["agreement"] == 75


def test_finds_are_read_with_their_base_circle(tmp_path):
    path = tmp_path / "finds.csv"
    path.write_text("scene,left,top,right,bottom,score\na,10,0,30,50,0.9\n")
    find = exam.read_finds(path).iloc[0]
    assert (find["row"], find["col"], find["radius"]) == (40, 20, 10)


def test_the_rejected_tanks_can_be_counted_again():
    visible = pd.DataFrame(
        {
            "scene": ["a", "a", "a", "a", "b"],
            "osm_id": ["w1", "small", "basin", "new", "w1"],
            "counts": [False, False, False, False, False],
        }
    )
    mapped = pd.DataFrame(
        {
            "osm_id": ["w1", "small", "basin"],
            "diameter": [30.0, 15.0, 45.0],
            "is_water": [False, False, True],
        }
    )
    errors = pd.DataFrame({"scene": ["a"] * 4, "osm_id": ["w1", "small", "basin", "new"]})
    again = exam.with_rejected(visible, mapped, errors)
    assert again["counts"].tolist() == [True, False, False, False, False]
    assert not visible["counts"].any()
