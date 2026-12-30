import json
import types

import numpy as np
import pytest

import cloud
from tanks import finder

SCENES = """scene,port,satellite,role,west,south,east,north
a1,A,ICEYE,train,65,0,65,0
a2,A,Umbra,train,65,0,65,0
b1,B,ICEYE,train,66,0,66,0
c1,C,ICEYE,train,67,0,67,0
t1,T,ICEYE,tune,84,0,84,0
x1,X,ICEYE,test,88,0,88,0
x2,X,ICEYE,test,88,0,88,0
"""
PLACES = """scene,port,role,area_km2,up,side,strength
a1,A,train,25,0,0,0.9
a2,A,train,25,0,0,0.9
b1,B,train,25,0,0,0.9
t1,T,tune,25,0,0,0.9
x1,X,test,25,0,0,0.9
"""
VISIBLE = """scene,osm_id,row,col,radius,counts
a1,w1,1,1,20,True
b1,w2,1,1,20,True
"""


@pytest.fixture
def data(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    for name, text in (("scenes", SCENES), ("places", PLACES), ("visible", VISIBLE)):
        (folder / f"{name}.csv").write_text(text)
    (folder / "label_errors.csv").write_text("scene,osm_id\n")
    (folder / "left_out.csv").write_text("scene,reason\n")
    monkeypatch.chdir(tmp_path)
    return folder


def test_training_leaves_out_images_that_are_not_aligned(data):
    chosen, held = cloud.training_images(["ICEYE"], -1)
    assert chosen == {"train": ["a1", "b1"], "valid": ["t1"]}
    assert held == []


def test_training_on_a_fold_holds_ports_out(data):
    (data / "folds.csv").write_text("port,fold,tanks\nA,0,1\nB,1,1\n")
    chosen, held = cloud.training_images(["ICEYE", "Umbra"], 0)
    assert held == ["A"]
    assert chosen["train"] == ["b1"]


def test_searching_leaves_out_images_that_are_not_aligned(data):
    assert cloud.search_images("test", "", -1) == ["x1"]


def test_searching_a_fold_takes_the_held_out_ports(data):
    (data / "folds.csv").write_text("port,fold,tanks\nA,0,1\nB,1,1\n")
    assert cloud.search_images("train", "", 0) == ["a1"]
    with pytest.raises(ValueError, match="train"):
        cloud.search_images("tune", "", 0)


def test_finds_of_different_searches_do_not_share_a_file():
    assert cloud.finds_path("m", "tune", False, -1) == "cache/finds_m_tune.csv"
    assert cloud.finds_path("m", "train", True, 1) == "cache/finds_m_fold1_flip_train.csv"


def test_striking_stops_errors_counting_and_drops_left_out_images(data):
    (data / "label_errors.csv").write_text("scene,osm_id\na1,w1\n")
    (data / "left_out.csv").write_text("scene,reason\nb1,bad\n")
    cloud.strike.info.raw_f()
    assert (data / "visible.csv").read_text().splitlines()[1:] == ["a1,w1,1,1,20,False"]
    assert [row["scene"] for row in cloud.read("data/places.csv")] == ["a1", "a2", "t1", "x1"]


def test_a_left_out_row_for_an_unknown_image_is_refused(data):
    (data / "left_out.csv").write_text("scene,reason\nzz,bad\n")
    with pytest.raises(ValueError, match="zz"):
        cloud.left_out()


def test_an_error_row_for_an_unknown_image_is_refused(data):
    (data / "label_errors.csv").write_text("scene,osm_id\nzz,w1\n")
    with pytest.raises(ValueError, match="zz"):
        cloud.label_errors()


def test_the_weights_are_saved_with_what_made_them(tmp_path, monkeypatch):
    np.savez(tmp_path / "tiles_v2.npz", labels="abc")
    (tmp_path / "tiles_v2").mkdir()
    for scene in ("a1", "t1"):
        np.savez(tmp_path / "tiles_v2" / f"{scene}.npz", labels="abc")
    seen = {}

    def fake(source, chosen, folder, epochs, seed, rate, recipe):
        seen["recipe"] = recipe
        output = tmp_path / "output"
        output.mkdir()
        (output / "checkpoint_best_total.pth").write_text("w")
        return output

    monkeypatch.setattr(finder, "train", fake)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    monkeypatch.setattr(cloud, "volume", types.SimpleNamespace(commit=lambda: None))
    chosen = {"train": ["a1"], "valid": ["t1"]}
    cloud.train.local("m", "tiles_v2", chosen, 2, 7, 1e-4, {"size": "large"}, 1, ["B"])
    saved = json.loads((tmp_path / "models" / "m" / "run.json").read_text())
    assert seen["recipe"] == finder.Recipe(size="large")
    assert (saved["seed"], saved["fold"], saved["held_ports"]) == (7, 1, ["B"])
    assert saved["label_commit"] == "abc"
    assert saved["recipe"]["size"] == "large"
    assert saved["recipe"]["augmentation"].keys() == finder.AUGMENTATION.keys()
    assert cloud.saved_recipe("m") == saved["recipe"]
    assert cloud.saved_recipe("other") == {}


class Remote:
    def __init__(self, answer):
        self.answer = answer
        self.jobs = []

    def starmap(self, jobs, return_exceptions):
        self.jobs = list(jobs)
        return [self.answer(*job) for job in self.jobs]


def located(scene, outlines, spot):
    strength = 0.2 if scene["scene"] == "b1" else 0.9
    place = {"scene": scene["scene"], "port": scene["port"], "role": scene["role"]}
    place |= {"area_km2": 25, "up": 0, "side": 0, "strength": strength}
    seen = [{"scene": scene["scene"], "osm_id": osm, "counts": True} for osm in ("w1", "w2")]
    return place, seen


def test_aligning_keeps_only_aligned_images_and_obeys_the_label_check(data, monkeypatch):
    (data / "label_errors.csv").write_text("scene,osm_id\na1,w1\n")
    (data / "left_out.csv").write_text("scene,reason\nc1,bad\n")
    remote = Remote(located)
    monkeypatch.setattr(cloud, "every_outline", lambda: "")
    monkeypatch.setattr(cloud, "place", remote)
    cloud.align.info.raw_f()
    scenes = [row["scene"] for row in cloud.read("data/places.csv")]
    assert scenes == ["a1", "a2", "t1", "x1", "x2"]
    assert "c1" not in [job[0]["scene"] for job in remote.jobs]
    seen = {(row["scene"], row["osm_id"]): row["counts"] for row in cloud.read("data/visible.csv")}
    assert (seen["a1", "w1"], seen["a1", "w2"]) == ("False", "True")
    assert not any(scene in ("b1", "c1") for scene, _ in seen)


def test_looking_again_keeps_the_shifts(data, monkeypatch):
    remote = Remote(located)
    monkeypatch.setattr(cloud, "every_outline", lambda: "")
    monkeypatch.setattr(cloud, "place", remote)
    cloud.align.info.raw_f(keep=True)
    assert [scene["scene"] for scene, _, _ in remote.jobs] == ["a1", "a2", "b1", "t1", "x1"]
    assert all(spot["strength"] == "0.9" for _, _, spot in remote.jobs)


def test_a_failed_image_leaves_the_tables_alone(data, monkeypatch):
    monkeypatch.setattr(cloud, "every_outline", lambda: "")
    monkeypatch.setattr(cloud, "place", Remote(lambda *job: RuntimeError("lost")))
    with pytest.raises(SystemExit):
        cloud.align.info.raw_f()
    assert (data / "places.csv").read_text() == PLACES


def test_tiles_are_cut_without_label_errors_and_unaligned_images(data, monkeypatch):
    (data / "label_errors.csv").write_text("scene,osm_id\na1,w1\n")
    (data / "tanks.csv").write_text("osm_id\nw1\n")
    remote = Remote(lambda scene, *rest: {"scene": scene["scene"], "tiles": 1, "boxes": 2})
    monkeypatch.setattr(cloud, "cut_tiles", remote)
    monkeypatch.setattr(cloud, "label_commit", lambda: "abc")
    cloud.tile.info.raw_f(mapped_only=True)
    cut = {job[0]["scene"]: job[3:] for job in remote.jobs}
    assert sorted(cut) == ["a1", "a2", "b1", "t1"]
    assert cut["a1"] == ("tiles_map_v3", {"w1"}, "abc", cloud.EMPTY_SHARE, 8.0, 0.0)
    assert cut["b1"] == ("tiles_map_v3", set(), "abc", cloud.EMPTY_SHARE, 8.0, 0.0)


def test_more_empty_tiles_go_to_their_own_folder(data, monkeypatch):
    (data / "tanks.csv").write_text("osm_id\nw1\n")
    (data / "unmapped.csv").write_text("osm_id\nnew1\n")
    remote = Remote(lambda scene, *rest: {"scene": scene["scene"], "tiles": 1, "boxes": 2})
    monkeypatch.setattr(cloud, "cut_tiles", remote)
    monkeypatch.setattr(cloud, "label_commit", lambda: "abc")
    cloud.tile.info.raw_f(empty_share=1.0)
    assert {(job[3], job[6]) for job in remote.jobs} == {("tiles_v3_empty", 1.0)}
    assert not (data / "tiles.csv").exists()


def test_one_satellite_can_be_cut_into_a_named_folder(data, monkeypatch):
    (data / "tanks.csv").write_text("osm_id\nw1\n")
    (data / "unmapped.csv").write_text("osm_id\nnew1\n")
    remote = Remote(lambda scene, *rest: {"scene": scene["scene"], "tiles": 1, "boxes": 2})
    monkeypatch.setattr(cloud, "cut_tiles", remote)
    monkeypatch.setattr(cloud, "label_commit", lambda: "abc")
    cloud.tile.info.raw_f(smallest=12, share=0.5, satellite="ICEYE", folder="tiles_new")
    assert sorted(job[0]["scene"] for job in remote.jobs) == ["a1", "b1", "t1"]
    assert {(job[3], job[7], job[8]) for job in remote.jobs} == {("tiles_new", 12, 0.5)}
    assert not (data / "tiles.csv").exists()


def test_searching_the_test_images_needs_the_flag(data):
    with pytest.raises(SystemExit, match="--exam"):
        cloud.search.info.raw_f("name", "test")


def test_a_whole_search_with_a_failed_image_writes_nothing(tmp_path):
    path = tmp_path / "finds.csv"
    rows = [{"scene": "x1", "score": 0.9}, {"scene": "x1", "score": 0.01}]
    with pytest.raises(SystemExit, match="nothing written"):
        cloud.save_finds(path, [rows, ValueError("lost")], 0.05, whole=True)
    assert not list(tmp_path.iterdir())
    assert cloud.save_finds(path, [rows], 0.05, whole=True) == 1
    assert path.read_text().splitlines() == ["scene,score", "x1,0.9"]


def test_aligning_the_training_images_keeps_every_other_row(data, monkeypatch):
    (data / "tanks.csv").write_text("osm_id\nw1\n")
    (data / "unmapped.csv").write_text("osm_id\n")
    (data / "places.csv").write_text(
        "scene,port,role,area_km2,up,side,strength\na1,A,train,25,0,0,0.9\nx1,X,test,25,0,0,0.9\n"
    )
    (data / "visible.csv").write_text(
        "scene,osm_id,row,col,radius,counts\na1,w1,1,1,20,True\nx1,w5,1,1,20,True\n"
    )
    before = (data / "places.csv").read_text()
    asked = []

    def starmap(jobs, **options):
        asked.extend(scene["scene"] for scene, *_ in jobs)
        for scene, _, spot in jobs:
            rows = [
                {"scene": scene["scene"], "osm_id": name, "row": 1, "col": 1, "radius": 20}
                | {"counts": False}
                for name in ("w1", "new0000")
            ]
            yield spot, rows

    monkeypatch.setattr(cloud.place, "starmap", starmap)
    cloud.align.info.raw_f(keep=True, training=True)
    assert asked == ["a1"]
    assert (data / "places.csv").read_text() == before
    assert (data / "visible.csv").read_text().split()[1:] == [
        "a1,w1,1,1,20,False",
        "a1,new0000,1,1,20,False",
        "x1,w5,1,1,20,True",
    ]
