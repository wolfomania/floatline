import numpy as np
import pytest

from tanks import tiles


def test_windows_cover_the_whole_image_with_overlap():
    corners = tiles.corners(size=2000, tile=576, step=384)
    assert corners[0] == 0
    assert corners[-1] == 2000 - 576
    assert max(np.diff(corners)) <= 384


def test_windows_of_a_small_image():
    assert tiles.corners(size=400, tile=576, step=384) == [0]


def test_clip_keeps_boxes_that_are_mostly_inside():
    boxes = np.array([[10, 10, 50, 50], [560, 10, 640, 90], [-10, 100, 90, 200]], float)
    clipped, kept = tiles.clip(boxes, tile=576, share=0.6)
    assert kept.tolist() == [True, False, True]
    np.testing.assert_allclose(clipped[1], [0, 100, 90, 200])


def test_merge_removes_repeats_from_overlapping_tiles():
    boxes = np.array([[0, 0, 40, 60], [2, 1, 41, 60], [200, 0, 240, 60]], float)
    keep = tiles.merge(boxes, np.array([0.7, 0.9, 0.5]), overlap=0.5)
    assert sorted(keep.tolist()) == [1, 2]


def test_merge_keeps_neighbours_that_only_touch():
    boxes = np.array([[0, 0, 40, 60], [38, 0, 78, 60]], float)
    assert len(tiles.merge(boxes, np.array([0.7, 0.9]), overlap=0.5)) == 2


def test_merge_of_nothing():
    assert tiles.merge(np.empty((0, 4)), np.empty(0), overlap=0.5).size == 0


@pytest.mark.parametrize(("height", "expected"), [(12.0, 12.0), (float("nan"), 15.0)])
def test_unknown_heights_use_the_typical_value(height, expected):
    assert tiles.typical_height(np.array([40.0]), np.array([height])) == pytest.approx(expected)


def one_by_one(boxes, scores, overlap=0.5):
    waiting, kept = np.argsort(-scores, kind="stable"), []
    while waiting.size:
        best, rest = waiting[0], waiting[1:]
        kept.append(best)
        waiting = rest[tiles.iou(boxes[best], boxes[rest]) < overlap]
    return kept


@pytest.mark.filterwarnings("ignore:invalid value")
def test_merge_by_cells_keeps_what_comparing_every_pair_keeps():
    rng = np.random.default_rng(0)
    corner = rng.uniform(0, 300, (3000, 2))
    size = rng.uniform(5, 60, (3000, 2))
    size[::200] = 0
    boxes = np.column_stack([corner, corner + size])
    scores = rng.integers(1, 100, len(boxes)) / 100
    assert tiles.merge(boxes, scores).tolist() == one_by_one(boxes, scores)
