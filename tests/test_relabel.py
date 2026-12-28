import numpy as np
import pandas as pd
import pytest

from tanks import dataset, exam, relabel
from tanks.frame import Frame
from tanks.rings import Placement

FRAME = Frame(lon=10.0, lat=50.0, bearing=0.0, layover=1.0, size=2000, pixel=0.5)
STILL = Placement(0.0, 0.0, 0.9)


def box(row, col, radius=30.0):
    return [col - radius, row - radius - 20, col + radius, row + radius]


def pooled(*rows):
    table = pd.DataFrame(rows, columns=["scene", "group", "score", "row", "col", "radius"])
    sides = [box(r.row, r.col, r.radius) for r in table.itertuples()]
    return table.assign(**dict(zip(relabel.SIDES, np.array(sides).T, strict=True)))


def test_best_keeps_the_strongest_box_of_a_group():
    boxes = pooled(("a", 0, 0.2, 100, 100, 30), ("a", 0, 0.9, 105, 100, 30))
    assert relabel.best(boxes)["row"].tolist() == [105]


def test_known_tanks_take_the_nearest_size_of_the_port():
    counted = pd.DataFrame({"port": ["A", "A", "B"], "radius": [20.0, 40.0, 33.0]})
    wanted = pd.DataFrame({"port": ["A", "A", "C"], "radius": [38.0, 39.0, 30.0]})
    assert relabel.known_tanks(counted, wanted)["radius"].tolist() == [40.0, 20.0, 33.0]


def test_plan_asks_for_controls_of_the_sizes_of_the_boxes():
    places = pd.DataFrame({"scene": ["a"], "port": ["A"]})
    visible = pd.DataFrame(
        {"scene": "a", "osm_id": [f"w{i}" for i in range(40)], "row": 100.0, "col": 100.0}
    ).assign(radius=30.0, counts=True)
    boxes = pooled(*[("a", i, 0.5, 500, 100 * i, 30) for i in range(38)]).assign(port="A")
    job = relabel.plan(places, visible, boxes, {"mean3": boxes})[0]
    kinds = pd.Series([item["kind"] for item in job["items"]]).value_counts()
    assert kinds.to_dict() == {"box": 38, "tank": 6}
    assert job["empties"] == [30.0] * 6


def test_an_empty_place_has_the_size_asked_for():
    image = np.full((3000, 3000), 100, "uint8")
    known = pd.DataFrame({"row": [1500.0], "col": [1500.0], "radius": [30.0], "counts": [False]})
    place = exam.empty_place(image, known, np.random.default_rng(0), 12.0)
    assert place["radius"] == 12.0


def test_parts_split_the_sheets_in_order():
    assert relabel.parts(10, 3) == [(0, 3), (4, 6), (7, 9)]


def test_the_files_of_one_reader_are_joined(tmp_path):
    for name, number in (("a_1", 0), ("a_2", 1)):
        (tmp_path / f"{name}.csv").write_text(f"number,answer\n{number},yes\n")
    found = relabel.answers_of([f"a={tmp_path}/a_1.csv", f"a={tmp_path}/a_2.csv"])
    assert found["a"]["number"].tolist() == [0, 1]


def test_only_boxes_that_both_readers_accept_are_taken():
    table = pd.DataFrame(
        {
            "number": range(4),
            "kind": ["box", "box", "tank", "empty"],
            "group": [0, 1, -1, -1],
            "a": ["yes", "yes", "yes", "no"],
            "b": ["yes", "unsure", "yes", "no"],
        }
    )
    boxes = pooled(("x", 0, 0.5, 100, 100, 30), ("x", 1, 0.5, 300, 300, 30))
    taken, summary = relabel.accepted(table, boxes, ["a", "b"])
    assert taken["group"].tolist() == [0]
    assert (summary["accepted_boxes"], summary["one_reader_only"]) == (1, 1)


def test_an_added_tank_falls_on_its_box_and_repeats_nothing():
    places = pd.DataFrame({"scene": ["a"], "port": ["A"], "up": 0.0, "side": 0.0, "strength": 0.9})
    frames = pd.DataFrame([{"scene": "a", **FRAME.as_dict()}])
    empty = pd.DataFrame(columns=["osm_id", "port", "lon", "lat", "diameter", "height"])
    boxes = pooled(("a", 0, 0.9, 500, 500, 30), ("a", 1, 0.8, 505, 500, 30)).assign(port="A")
    new = relabel.additions(boxes, places, frames, empty, empty)
    assert new["osm_id"].tolist() == ["new0000"]
    again = dataset.boxes(FRAME, new.assign(height=new["height"].astype(float)))
    assert np.allclose(again[0], box(500, 500), atol=0.3)
    assert relabel.additions(boxes, places, frames, empty, new).empty


def test_a_wide_outline_goes_when_most_of_its_views_are_rejected():
    table = pd.DataFrame(
        {
            "kind": "oversized",
            "osm_id": ["w1"] * 3 + ["w2"] * 3,
            "a": ["no", "no", "yes", "no", "yes", "yes"],
            "b": ["no"] * 6,
        }
    )
    visible = pd.DataFrame({"scene": ["u1", "u2", "u1"], "osm_id": ["w1", "w1", "w2"]})
    errors = relabel.oversized_errors(table, ["a", "b"], visible)
    assert errors.values.tolist() == [["u1", "w1"], ["u2", "w1"]]


@pytest.fixture
def tiles(tmp_path):
    data, source = tmp_path / "data", tmp_path / "old"
    data.mkdir()
    source.mkdir()
    spot = "0,0,0.9"
    (data / "places.csv").write_text(
        f"scene,port,role,up,side,strength\na,A,train,{spot}\nt,T,tune,{spot}\n"
    )
    pd.DataFrame([{"scene": "a", **FRAME.as_dict()}]).to_csv(data / "frames.csv", index=False)
    lat, lon = (float(v) for v in reversed(FRAME.to_world(300, 300)))
    header = "osm_id,lon,lat,diameter,height"
    (data / "tanks.csv").write_text(f"{header}\nw1,{lon},{lat},30,10\nw9,{lon + 1},{lat},30,10\n")
    (data / "unmapped.csv").write_text(f"{header}\nw8,{lon - 1},{lat},30,10\n")
    (data / "label_errors.csv").write_text("scene,osm_id\n")
    for name in ("a", "t"):
        np.savez_compressed(
            source / f"{name}.npz",
            pixels=np.ones((1, 4, 4), "uint8"),
            corners=np.array([[0, 0]]),
            owner=np.empty(0, int),
            boxes=np.empty((0, 4)),
            labels="old",
        )
    return data, source


def test_retiling_writes_changed_files_and_links_the_others(tiles, tmp_path):
    data, source = tiles
    changed = relabel.retile(source, tmp_path / "new", "commit", data)
    assert changed == {"a": 1}
    assert (tmp_path / "new" / "t.npz").samefile(source / "t.npz")
    with np.load(tmp_path / "new" / "a.npz") as saved:
        assert str(saved["labels"]) == "commit"
    assert relabel.check_tiles(source, tmp_path / "new", data)["changed"] == ["a.npz"]


def test_a_duplicate_outline_is_left_out_of_the_tiles(tiles):
    data, source = tiles
    (data / "duplicates.csv").write_text("osm_id,kept\nw1,w0\n")
    assert relabel.retile(source, None, data=data) == {}


TABLES = {
    "places": "scene,port,role\nICEYE_a,A,train\nICEYE_x,X,test\n",
    "visible": "scene,osm_id,row,col,radius,counts\n"
    "ICEYE_a,w1,1,1,20,True\nICEYE_x,w2,1,1,20,True\n",
    "unmapped": "osm_id\n",
    "label_errors": "scene,osm_id\n",
}


def write(folder, changed):
    for name, text in (TABLES | changed).items():
        (folder / f"{name}.csv").write_text(text)


def test_an_added_row_on_a_training_image_passes_the_check(tmp_path):
    write(tmp_path, {"visible": TABLES["visible"] + "ICEYE_a,new0000,5,5,20,False\n"})
    assert relabel.check_tables(TABLES, tmp_path)["new_rows"] == 1


@pytest.mark.parametrize("row", ["ICEYE_x,new0000,5,5,20,False\n", "ICEYE_a,new0000,5,5,20,True\n"])
def test_a_row_on_a_test_image_or_a_counted_one_fails_the_check(tmp_path, row):
    write(tmp_path, {"visible": TABLES["visible"] + row})
    with pytest.raises(SystemExit):
        relabel.check_tables(TABLES, tmp_path)


def test_replaced_swaps_the_rows_of_the_new_images_only():
    rows = [{"scene": "b", "n": 1}, {"scene": "a", "n": 2}]
    assert dataset.replaced(rows, [{"scene": "b", "n": 3}]) == [
        {"scene": "a", "n": 2},
        {"scene": "b", "n": 3},
    ]
