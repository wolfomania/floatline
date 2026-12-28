import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from tanks import story


def record(run, group=None, seed=0, **extra):
    return {"run": run, "group": group or run, "settings": {"seed": seed}, **extra}


def test_a_combined_run_stands_for_the_models_of_its_seeds():
    records = [record("base", seed=0), record("base_seed_1", "base", 1)]
    mean = record("mean", combines=[0, 1], compare_with="base")
    assert [m["run"] for m in story.members("mean", [*records, mean])] == ["base", "base_seed_1"]
    assert story.members("base", records) == [records[0]]


def test_label_counts_are_given_per_role():
    scenes = pd.DataFrame({"scene": ["a", "b", "c"], "role": ["train", "train", "test"]})
    places = pd.DataFrame({"scene": ["a", "c"]})
    visible = pd.DataFrame({"scene": ["a", "a", "c"], "counts": [True, False, True]})
    errors = pd.DataFrame({"scene": ["a"], "osm_id": ["w1"]})
    gone = pd.DataFrame({"scene": ["b"]})
    table = story.label_counts(scenes, places, visible, errors, gone)
    assert table.loc["train"].tolist() == [2, 1, 1, 1, 1]
    assert table.loc["test"].tolist() == [1, 1, 0, 0, 1]


def test_the_examples_of_a_run_come_before_the_shared_ones(tmp_path):
    assert story.example_file("mean", tmp_path) == tmp_path / "examples.csv"
    (tmp_path / "examples_mean.csv").write_text("")
    assert story.example_file("mean", tmp_path) == tmp_path / "examples_mean.csv"


def test_example_boxes_are_placed_in_the_crop(monkeypatch):
    places = pd.DataFrame({"scene": ["t", "r"], "role": ["tune", "check"], "port": ["T", "R"]})
    places["area_km2"] = 100.0
    visible = pd.DataFrame(
        {"scene": ["t", "r"], "row": 1100.0, "col": 1100.0, "radius": 30.0, "counts": True}
    )
    box = {"left": 1070.0, "top": 1070.0, "right": 1130.0, "bottom": 1130.0}
    finds = pd.DataFrame([{**box, "row": 1100.0, "col": 1100.0, "radius": 30.0, "score": 0.9}])
    scene = {"tune": "t", "check": "r"}
    monkeypatch.setattr(
        story, "saved_finds", lambda record, role, fold: finds.assign(scene=scene[role])
    )
    boxes = story.example_boxes({"run": "mean"}, places, visible)
    assert boxes["kind"].tolist() == ["found", "found"]
    assert boxes["run"].tolist() == ["mean", "mean"]
    assert (boxes["right"] - boxes["left"]).tolist() == [24.0, 24.0]


def test_the_test_table_has_one_row_per_method_label_set_and_stage():
    scores = {"found_20": 1.0, "found_50": 2.0, "found_100": 3.0, "found_20_100": 2.5}
    block = {"methods": {"finder": scores, "base_s0": scores, "ring search": scores}}
    both = {"after_label_check": block, "all_mapped": block}
    assert len(story.exam_table({"before": both})) == 4
    table = story.exam_table({"before": both, "after": both})
    assert len(table) == 8
    assert table["20-100, %"].eq(2.5).all()


def test_the_pictures_draw_one_line_per_model_and_run():
    history = pd.DataFrame(
        {"epoch": [0, 1, 0, 1], "half": [0, 0, 1, 1], "train_loss": 1.0, "map_50_95": 0.4}
    )
    axes = story.training_curves({"base": history}).axes
    assert [len(axis.lines) for axis in axes] == [2, 2]
    axes = story.found_curves({"a": [1.0] * 25, "b": [2.0] * 25}).axes
    assert len(axes[0].lines) == 2
    boxes = pd.DataFrame(
        [{"left": 1, "top": 1, "right": 5, "bottom": 5, "kind": "found", "run": "a"}]
    )
    axis = story.found_and_missed(np.zeros((10, 10)), boxes, "T").axes[0]
    assert len(axis.patches) == 5
