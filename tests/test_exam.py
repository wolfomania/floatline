import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tanks import compare, exam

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


def test_the_command_needs_the_flag_and_two_readers(project):
    seeds = ["--seeds", "s0", "s1", "s2"]
    with pytest.raises(SystemExit, match="--exam"):
        exam.main(seeds)
    with pytest.raises(SystemExit):
        exam.main([*seeds, "--exam"])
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


def test_the_boxes_to_judge_are_those_on_no_listed_tank(project):
    places, visible, found = found_in(project)
    boxes = exam.unmatched(places, visible, found["s0"])
    assert boxes[["scene", "row", "col"]].to_numpy().tolist() == [["a", 1500, 1500]]


def test_overlapping_boxes_of_all_methods_share_one_crop(project):
    places, visible, found = found_in(project)
    pooled = exam.pool(places, visible, found)
    assert set(pooled["method"]) == {"finder", "s0", "s1", "s2", "ring search"}
    assert pooled.groupby("group").size().sort_values().tolist() == [1, 5]
    jobs = exam.plan(places, visible, pooled)
    kinds = [item["kind"] for job in jobs for item in job["items"]]
    assert (kinds.count("box"), kinds.count("tank")) == (2, 3)
    assert sum(job["empties"] for job in jobs) == exam.FEWEST_CONTROLS


def crops_for(project, places, visible, found):
    pooled = exam.pool(places, visible, found)
    image = np.full((4000, 4000), 90, "uint8")
    made = [
        pair for job in exam.plan(places, visible, pooled) for pair in exam.crops_of(image, job)
    ]
    exam.lay(made, pooled, project / "crops")
    return pd.read_csv(project / "crops" / "key" / "key.csv")


def answers_for(key, project, say):
    paths = {}
    for name in ("a", "b"):
        paths[name] = project / f"answers_{name}.csv"
        given = pd.DataFrame({"number": key["number"], "answer": key.apply(say, axis=1)})
        given.to_csv(paths[name], index=False)
    return paths


def test_boxes_both_readers_call_a_tank_are_no_longer_wrong(project):
    places, visible, found = found_in(project)
    key = crops_for(project, places, visible, found)
    assert Image.open(project / "crops" / "reader" / "sheets" / "sheet_000.png").width > 1000
    far = key[(key["kind"] == "box") & (key["row"] == 1500)]["group"].iloc[0]

    def say(row):
        return "yes" if row["kind"] == "tank" or row["group"] == far else "no"

    paths = answers_for(key, project, say)
    record = exam.result(
        ["test"], ["s0", "s1", "s2"], [None], project / "work", paths, project / "crops"
    )
    assert record["readers"]["boxes"]["s0"] == {"judged": 1, "tanks": 1}
    assert record["readers"]["readers"]["a"]["empty_places_yes"] == 0
    before = record["before"]["after_label_check"]["methods"]["s0"]
    after = record["after"]["after_label_check"]["methods"]["s0"]
    assert after["average_precision"] > before["average_precision"]
    assert after["tanks"] == before["tanks"]


def test_a_reader_who_accepts_empty_places_is_refused(project):
    places, visible, found = found_in(project)
    key = crops_for(project, places, visible, found)
    paths = answers_for(key, project, lambda row: "yes")
    with pytest.raises(SystemExit, match="empty places"):
        exam.judgement(places, visible, found, project / "crops", paths)


def test_crops_of_other_finds_are_refused(project):
    places, visible, found = found_in(project)
    key = crops_for(project, places, visible, found)
    paths = answers_for(key, project, lambda row: "no")
    found["s0"] = found["s0"].assign(score=found["s0"]["score"] * 0.5)
    with pytest.raises(SystemExit, match="differ"):
        exam.judgement(places, visible, found, project / "crops", paths)


def test_a_crop_beyond_the_edge_is_filled_with_black():
    image = np.full((300, 300), 200, "uint8")
    packed = io.BytesIO()
    exam.picture(image, 10, 10, 20).save(packed, "PNG")
    assert np.asarray(Image.open(packed))[0, 0].tolist() == [0, 0, 0]


def test_a_port_without_counted_tanks_has_no_share():
    empty = compare.Port(np.empty(0), np.empty(0), 25.0)
    assert exam.shares(empty) == {"tanks": 0} | dict.fromkeys(exam.FOUND)
