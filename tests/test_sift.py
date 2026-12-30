import numpy as np
import pytest

from tanks import sift

BOXES = np.array([[10.0, 10, 30, 30], [100, 100, 140, 140], [200, 10, 240, 50]])
SIZES = np.array([10.0, 20.0, 20.0])


def tiles(path, boxes):
    pixels = np.full((1, 576, 576), 90, "uint8")
    pixels[0, :, 180:] = 0
    np.savez(
        path,
        pixels=pixels,
        corners=np.array([[0, 0]]),
        owner=np.zeros(len(boxes), int),
        boxes=boxes,
        labels="abc",
    )
    return path


def test_small_tanks_and_boxes_without_picture_are_dropped(tmp_path):
    source = tiles(tmp_path / "a.npz", BOXES)
    assert sift.sift(source, tmp_path / "new" / "a.npz", BOXES, SIZES) == (3, 1)
    with np.load(tmp_path / "new" / "a.npz") as saved:
        assert saved["boxes"].tolist() == [BOXES[1].tolist()]
        assert saved["owner"].tolist() == [0]
        assert str(saved["labels"]) == "abc"


def test_a_box_without_a_tank_stops_the_copy(tmp_path):
    source = tiles(tmp_path / "a.npz", BOXES + 3)
    with pytest.raises(ValueError, match="no tank"):
        sift.sift(source, tmp_path / "b.npz", BOXES, SIZES)
