import numpy as np
import pytest

from tanks import fuse as fusion
from tanks.fuse import fuse


def only(*boxes):
    return np.array(boxes, float).reshape(-1, 5)


def test_missing_seed_counts_as_zero_and_box_is_score_weighted():
    boxes, scores = fuse([only([0, 0, 10, 10, 0.9]), only([1, 0, 11, 10, 0.3]), only()])

    assert scores.tolist() == pytest.approx([0.4])
    assert boxes.tolist() == [pytest.approx([0.25, 0, 10.25, 10])]


def test_one_group_takes_one_box_from_each_seed():
    boxes, scores = fuse(
        [only([0, 0, 10, 10, 0.9]), only([0, 0, 10, 10, 0.6], [2, 0, 12, 10, 0.3]), only()]
    )

    assert scores.tolist() == pytest.approx([0.5, 0.1])
    assert len(boxes) == 2


def test_overlap_at_the_limit_joins_and_below_it_does_not():
    _, joined = fuse([only([0, 0, 10, 10, 0.9]), only([0, 0, 10, 20, 0.6]), only()])
    _, apart = fuse([only([0, 0, 10, 10, 0.9]), only([0, 0, 10, 21, 0.6]), only()])

    assert joined.tolist() == pytest.approx([0.5])
    assert apart.tolist() == pytest.approx([0.3, 0.2])


def test_grid_gives_the_same_groups_as_all_pairs():
    random = np.random.default_rng(0)
    seeds = []
    for _ in range(3):
        corner = random.uniform(0, 600, (400, 2))
        size = random.uniform(5, 120, (400, 2))
        seeds.append(np.column_stack([corner, corner + size, random.uniform(0.05, 1, 400)]))

    boxes, scores = fuse(seeds)
    wide_boxes, wide_scores = fuse(seeds, cell=1e9)

    assert np.array_equal(boxes, wide_boxes)
    assert np.array_equal(scores, wide_scores)


def test_no_boxes_at_all():
    boxes, scores = fuse([only(), only(), only()])

    assert boxes.shape == (0, 4)
    assert scores.shape == (0,)


HEADER = "scene,left,top,right,bottom,score\n"


def saved(folder, run, *rows):
    text = HEADER + "".join(f"{row}\n" for row in rows)
    (folder / f"finds_{run}_fold1_check.csv").write_text(text)


def test_the_command_writes_the_average_of_three_runs_scene_by_scene(tmp_path):
    saved(tmp_path, "one", "a,0,0,10,10,0.9", "b,0,0,10,10,0.6")
    saved(tmp_path, "two", "a,0,0,10,10,0.3")
    saved(tmp_path, "three", "b,50,0,60,10,0.3")
    arguments = ["--cache", str(tmp_path), "--runs", "one", "two", "three", "--name", "all"]

    fusion.main([*arguments, "--halves", "1", "--roles", "check"])

    assert (tmp_path / "finds_all_fold1_check.csv").read_text() == (
        HEADER
        + "a,0.0,0.0,10.0,10.0,0.4\n"
        + "b,0.0,0.0,10.0,10.0,0.2\n"
        + "b,50.0,0.0,60.0,10.0,0.1\n"
    )


def test_the_output_may_not_replace_one_of_the_runs(tmp_path):
    arguments = ["--cache", str(tmp_path), "--runs", "one", "two", "three", "--name", "two"]

    with pytest.raises(SystemExit):
        fusion.main(arguments)
