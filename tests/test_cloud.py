import json
import types

import numpy as np
import pytest

from tanks import dataset, finder

pytest.importorskip("modal")
import cloud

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


def test_a_model_of_the_run_table_is_found_by_its_name():
    model = cloud.model_of("NEW_s0_A")
    assert (model["tiles"], model["schedule"], model["epochs"]) == ("tiles_v5", "cosine", 3)
    with pytest.raises(SystemExit, match="FINAL_s0_all"):
        cloud.model_of("NONE")


def test_a_left_out_row_for_an_unknown_image_is_refused(data):
    (data / "left_out.csv").write_text("scene,reason\nzz,bad\n")
    with pytest.raises(ValueError, match="zz"):
        cloud.left_out()


def test_an_error_row_for_an_unknown_image_is_refused(data):
    (data / "label_errors.csv").write_text("scene,osm_id\nzz,w1\n")
    with pytest.raises(ValueError, match="zz"):
        cloud.label_errors()


def test_the_weights_are_saved_with_what_made_them(tmp_path, monkeypatch):
    (tmp_path / "tiles_v5").mkdir()
    np.savez(tmp_path / "tiles_v5" / "a1.npz", labels="abc")

    def fake(source, images, folder, epochs, seed, rate, schedule):
        output = tmp_path / "output"
        output.mkdir()
        (output / "epoch_1.pth").write_text("last")
        return output

    monkeypatch.setattr(finder, "train", fake)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    monkeypatch.setattr(cloud, "volume", types.SimpleNamespace(commit=lambda: None))
    model = {"name": "m", "tiles": "tiles_v5", "rate": 1e-4, "schedule": "cosine"}
    cloud.train.local(model | {"epochs": 2, "seed": 7, "group": "all"}, ["a1"])
    saved = json.loads((tmp_path / "models" / "m" / "run.json").read_text())
    assert (saved["seed"], saved["images"], saved["label_commit"]) == (7, ["a1"], "abc")
    assert (tmp_path / "models" / "m" / "model.pth").read_text() == "last"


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


def cutting(monkeypatch):
    remote = Remote(lambda scene, *rest: {"scene": scene["scene"], "tiles": 1, "boxes": 2})
    monkeypatch.setattr(cloud, "cut_tiles", remote)
    monkeypatch.setattr(cloud, "every_outline", lambda: "")
    monkeypatch.setattr(cloud, "label_commit", lambda: "abc")
    return remote


def test_tiles_are_cut_without_label_errors_and_unaligned_images(data, monkeypatch):
    (data / "label_errors.csv").write_text("scene,osm_id\na1,w1\n")
    remote = cutting(monkeypatch)
    cloud.tile.info.raw_f()
    cut = {job[0]["scene"]: job[3:] for job in remote.jobs}
    assert sorted(cut) == ["a1", "a2", "b1", "t1"]
    assert cut["a1"] == ("tiles_v5", {"w1"}, "abc", dataset.LEARNED, dataset.FILLED)
    assert cut["b1"] == ("tiles_v5", set(), "abc", dataset.LEARNED, dataset.FILLED)
    assert len(cloud.read("data/tiles.csv")) == 4


def test_one_satellite_can_be_cut_into_a_named_folder(data, monkeypatch):
    remote = cutting(monkeypatch)
    cloud.tile.info.raw_f(smallest=8, share=0.1, satellite="ICEYE", folder="tiles_new")
    assert sorted(job[0]["scene"] for job in remote.jobs) == ["a1", "b1", "t1"]
    assert {(job[3], job[6], job[7]) for job in remote.jobs} == {("tiles_new", 8, 0.1)}
    cloud.tile.info.raw_f(satellite="ICEYE")
    assert not (data / "tiles.csv").exists()


def test_a_search_with_a_failed_image_writes_nothing(tmp_path):
    path = tmp_path / "finds.csv"
    rows = [
        {"scene": "x1", "left": 1, "top": 2, "right": 3, "bottom": 4, "score": 0.9},
    ]
    with pytest.raises(SystemExit, match="nothing written"):
        cloud.save_finds(path, [rows, ValueError("lost")])
    assert not list(tmp_path.iterdir())
    assert cloud.save_finds(path, [rows]) == 1
    assert path.read_text().splitlines() == ["scene,left,top,right,bottom,score", "x1,1,2,3,4,0.9"]
