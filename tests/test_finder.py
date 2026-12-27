import numpy as np
import pytest

from tanks import finder

SCENES = [
    {"scene": "a", "role": "train", "satellite": "ICEYE"},
    {"scene": "b", "role": "train", "satellite": "Umbra"},
    {"scene": "c", "role": "tune", "satellite": "ICEYE"},
    {"scene": "d", "role": "test", "satellite": "ICEYE"},
]


def test_choose_never_takes_test_images():
    chosen = finder.choose(SCENES, ["ICEYE", "Umbra"])
    assert chosen == {"train": ["a", "b"], "valid": ["c"]}


def test_choose_can_leave_out_a_satellite():
    assert finder.choose(SCENES, ["ICEYE"])["train"] == ["a"]


def test_load_gives_each_tile_its_own_boxes(tmp_path):
    path = tmp_path / "scene.npz"
    np.savez(
        path,
        pixels=np.zeros((2, 4, 4), "uint8"),
        corners=np.array([[0, 0], [0, 384]]),
        owner=np.array([1, 1]),
        boxes=np.array([[1.0, 1, 2, 2], [2, 2, 3, 3]]),
    )
    (first, empty), (_, full) = finder.load(path)
    assert first == "scene"
    assert len(empty.boxes) == 0
    assert (full.row, full.col, len(full.boxes)) == (0, 384, 2)


def test_rows_round_the_numbers():
    row = finder.rows("a", np.array([[1.23, 2, 3, 4]]), np.array([0.98764]))[0]
    assert row == {
        "scene": "a",
        "left": pytest.approx(1.2),
        "top": 2.0,
        "right": 3.0,
        "bottom": 4.0,
        "score": 0.9876,
    }
