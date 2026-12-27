import json

import numpy as np
import pandas as pd
import pytest

from tanks import dataset
from tanks.frame import Frame

VIEW = Frame(lon=4.15, lat=51.95, bearing=20, layover=1.4, size=1200, pixel=0.5)


def tanks(*rows):
    table = pd.DataFrame(rows, columns=["row", "col", "diameter", "height", "is_water"])
    lon, lat = VIEW.to_world(table["row"], table["col"])
    return table.assign(lon=lon, lat=lat)


def test_boxes_cover_base_and_rim():
    boxes = dataset.boxes(VIEW, tanks((600, 600, 40, 10, False)))
    np.testing.assert_allclose(boxes, [[560, 532, 640, 640]], atol=0.01)


def test_base_is_recovered_from_the_box():
    row, col, radius = dataset.base(np.array([[560, 532, 640, 640]], float))
    assert (row[0], col[0], radius[0]) == pytest.approx((600, 600, 40))


def test_tiles_with_tanks_are_kept_and_empty_ones_are_sampled():
    image = np.full((1200, 1200), 90, "uint8")
    cut = dataset.cut(image, np.array([[560, 532, 640, 640]], float), empty_share=0.5, seed=1)
    with_tanks = [tile for tile in cut if len(tile.boxes)]
    assert with_tanks
    assert len(cut) - len(with_tanks) == round(0.5 * len(with_tanks))


def test_every_tile_is_kept_when_searching():
    cut = dataset.cut(np.full((1200, 1200), 90, "uint8"), np.empty((0, 4)), 0, 0, everything=True)
    assert len(cut) == 9


def test_tiles_without_picture_are_skipped():
    assert dataset.cut(np.zeros((1200, 1200), "uint8"), np.empty((0, 4)), 1.0, seed=1) == []


def test_coco_file_lists_every_box(tmp_path):
    tile = dataset.Tile(0, 0, np.zeros((576, 576), "uint8"), np.array([[10, 20, 50, 80.0]]))
    dataset.save([("scene", tile)], tmp_path)
    content = json.loads((tmp_path / "_annotations.coco.json").read_text())
    assert content["annotations"][0]["bbox"] == [10, 20, 40, 60]
    assert (tmp_path / content["images"][0]["file_name"]).exists()
