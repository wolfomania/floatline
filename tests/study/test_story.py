import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from PIL import Image

from study import story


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


def test_example_files_hold_the_crop_without_dead_rows_and_its_boxes(tmp_path):
    places = pd.DataFrame({"scene": ["t"], "role": ["tune"], "port": ["T"], "area_km2": [100.0]})
    visible = pd.DataFrame(
        {"scene": ["t"], "row": 1100.0, "col": 1100.0, "radius": 30.0, "counts": True}
    )
    box = {"left": 1070.0, "top": 1070.0, "right": 1130.0, "bottom": 1130.0}
    finds = pd.DataFrame([{**box, "row": 1100.0, "col": 1100.0, "radius": 30.0, "score": 0.9}])
    finds["scene"] = "t"
    crop = np.full((800, 800), 100, "uint8")
    crop[:100] = 0
    windows = {"Tianjin": (places, visible, finds, 0.5)}
    table = story.write_examples(windows, lambda scene, top, left: crop, tmp_path)
    assert table["kind"].tolist() == ["found"]
    assert table[["width", "height", "score"]].to_numpy().tolist() == [[24.0, 24.0, 0.9]]
    _, top, _, boxes = story.window_boxes(places, visible, finds, 0.5)
    assert table["row"].iloc[0] == boxes["row"].iloc[0] - 100
    assert Image.open(tmp_path / "tianjin.jpg").size == (800, 700)
    assert pd.read_csv(tmp_path / "boxes.csv").columns.tolist() == story.COLUMNS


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
    boxes = pd.DataFrame([{"row": 1, "col": 1, "width": 4, "height": 4, "kind": "found"}])
    axis = story.found_and_missed(np.zeros((10, 10)), boxes, "T").axes[0]
    assert len(axis.patches) == 5
