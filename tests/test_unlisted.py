import numpy as np
import pandas as pd
import rasterio

from tanks import finder, unlisted
from tanks.dataset import Tile
from tanks.frame import Frame


def finds(*rows):
    return pd.DataFrame(rows, columns=["scene", "left", "top", "right", "bottom", "score"])


LISTED = pd.DataFrame({"row": [100.0], "col": [100.0], "radius": [20.0]})


def tile(row, col):
    return Tile(row, col, np.zeros((576, 576), "uint8"), np.empty((0, 4)))


def test_only_confident_boxes_off_every_outline_are_unlisted():
    table = finds(
        ("s", 80, 60, 120, 120, 0.9),
        ("s", 300, 260, 340, 340, 0.3),
        ("s", 500, 460, 540, 540, 0.29),
    )
    assert unlisted.unlisted(table, LISTED).tolist() == [[320.0, 300.0]]


def test_a_tile_holding_the_centre_of_an_unlisted_box_is_left_out():
    tiles = [tile(0, 0), tile(0, 384), tile(384, 0)]
    kept = unlisted.clear(tiles, np.array([[400.0, 300.0]]))
    assert [(one.row, one.col) for one in kept] == [(384, 0)]
    assert unlisted.clear(tiles, np.empty((0, 2))) == tiles


def test_a_centre_on_the_far_edge_lies_outside_the_tile():
    assert len(unlisted.clear([tile(0, 0)], np.array([[576.0, 10.0]]))) == 1


def test_the_saved_tiles_load_as_training_tiles(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    frame = Frame(10.0, 50.0, 0.0, 0.0, 960, 0.5)
    (lon,), (lat,) = frame.to_world([100.0], [100.0])
    tanks = pd.DataFrame(
        [["w1", lon, lat, 20.0, 10.0, "", False]],
        columns=["osm_id", "lon", "lat", "diameter", "height", "content", "is_water"],
    )
    tanks.to_csv(data / "tanks.csv", index=False)
    tanks.assign(osm_id="new0000", lat=lat + 1).to_csv(data / "unmapped.csv", index=False)
    pd.DataFrame([{"scene": "s", "up": 0, "side": 0, "strength": 1}]).to_csv(
        data / "places.csv", index=False
    )
    pd.DataFrame([{"scene": "s", **frame.as_dict()}]).to_csv(data / "frames.csv", index=False)
    LISTED.assign(scene="s").to_csv(data / "visible.csv", index=False)
    pd.DataFrame(columns=["scene", "osm_id"]).to_csv(data / "label_errors.csv", index=False)
    pd.DataFrame([{"scene": "s", "port": "P"}]).to_csv(data / "scenes.csv", index=False)
    with rasterio.open(
        tmp_path / "s.tif", "w", driver="GTiff", width=960, height=960, count=1, dtype="uint8"
    ) as target:
        target.write(np.full((960, 960), 7, "uint8"), 1)
    seeds = []
    for seed in range(3):
        seeds.append(tmp_path / f"finds{seed}.csv")
        finds(("s", 800, 800, 840, 860, 0.9)).to_csv(seeds[-1], index=False)
    (tmp_path / "names.txt").write_text("s\n")
    arguments = ["--data", data, "--scenes", tmp_path, "--finds", *seeds]
    arguments += ["--out", tmp_path / "tiles", "--labels", "abc", tmp_path / "names.txt"]
    unlisted.main([str(word) for word in arguments])
    pairs = finder.load(tmp_path / "tiles" / "s.npz")
    assert [(one.row, one.col, len(one.boxes)) for _, one in pairs] == [(0, 0, 1)]
    with np.load(tmp_path / "tiles" / "s.npz") as saved:
        assert str(saved["labels"]) == "abc"
