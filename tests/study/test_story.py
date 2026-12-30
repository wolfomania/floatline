import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from PIL import Image

from study import story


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


def test_the_picture_marks_every_kind_of_box():
    boxes = pd.DataFrame([{"row": 1, "col": 1, "width": 4, "height": 4, "kind": "found"}])
    axis = story.found_and_missed(np.zeros((10, 10)), boxes, "T").axes[0]
    assert len(axis.patches) == 5
