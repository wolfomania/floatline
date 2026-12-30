import csv

import numpy as np
import pytest
import rasterio

from study import exam
from tanks import finder, search
from tanks.frame import Frame

SCENE = "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP"
FRAME = Frame(lon=4.1, lat=51.95, bearing=0.0, layover=0.5, size=64, pixel=0.5)


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    asked = {"floors": []}

    def render(url, box, ground, target):
        asked.update(url=url, box=box)
        with rasterio.open(
            target, "w", driver="GTiff", width=64, height=64, count=1, dtype="uint8"
        ) as output:
            output.write(np.zeros((1, 64, 64), "uint8"))
        return FRAME

    def find(model, image, floor):
        asked["floors"].append(floor)
        return np.array([[22.0, 2, 42, 42], [0, 0, 4, 4]]), np.array([0.9, 0.3])

    monkeypatch.setattr(search, "render", render)
    monkeypatch.setattr(search, "Ground", lambda box: None)
    monkeypatch.setattr(finder, "open_model", lambda weights: weights)
    monkeypatch.setattr(finder, "find", find)
    for seed in range(3):
        (tmp_path / f"floatline-final-s{seed}.pth").write_bytes(b"")
    return asked


def run(tmp_path, *words):
    out = tmp_path / "boxes.csv"
    search.main([*words, "--weights", str(tmp_path), "--out", str(out)])
    with out.open() as source:
        return list(csv.DictReader(source))


def test_the_boxes_of_three_models_are_averaged_and_placed_on_the_map(stubbed, tmp_path):
    rows = run(tmp_path, SCENE)

    lon, lat = FRAME.to_world(42 - 10, 32)
    assert [row["score"] for row in rows] == ["0.9"]
    assert [rows[0][side] for side in ("left", "top", "right", "bottom")] == [
        "22.0",
        "2.0",
        "42.0",
        "42.0",
    ]
    assert float(rows[0]["lon"]) == pytest.approx(float(lon), abs=1e-6)
    assert float(rows[0]["lat"]) == pytest.approx(float(lat), abs=1e-6)
    assert stubbed["floors"] == [exam.FLOOR] * 3
    assert stubbed["box"] == (4.099233, 51.921128, 4.191388, 51.978073)


def test_a_lower_score_keeps_more_boxes_best_first(stubbed, tmp_path):
    rows = run(tmp_path, SCENE, "--score", "0.2")

    assert [row["score"] for row in rows] == ["0.9", "0.3"]


def test_an_address_needs_the_corners_of_the_area(stubbed, tmp_path):
    url = "https://example.org/image_GRD.tif"

    with pytest.raises(SystemExit, match="--box"):
        run(tmp_path, url)
    rows = run(tmp_path, url, "--box", "4.0", "51.9", "4.2", "52.0")

    assert stubbed["url"] == f"/vsicurl/{url}"
    assert rows[0]["scene"] == "image_GRD"


def test_an_unknown_image_and_missing_weights_stop_the_run(stubbed, tmp_path):
    with pytest.raises(SystemExit, match="scenes.csv"):
        run(tmp_path, "nothing")
    (tmp_path / "floatline-final-s2.pth").unlink()
    with pytest.raises(SystemExit, match="floatline-final-s2.pth"):
        run(tmp_path, SCENE)
