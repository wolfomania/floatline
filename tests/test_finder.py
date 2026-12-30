import json
import sys
import types

import numpy as np
import pytest

from tanks import finder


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


@pytest.fixture
def calls(monkeypatch):
    made = []

    class Model:
        def __init__(self, **settings):
            made.append(("open", settings))

        def train(self, **settings):
            made.append(("train", settings))

        def inference(self, **settings):
            return self

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRMedium=Model))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="float16"))
    monkeypatch.setattr(finder, "keep_epochs", lambda output: made.append(("keep", output)))
    return made


def scene_file(folder, full=20, empty=4):
    count = full + empty
    np.savez(
        folder / "s.npz",
        pixels=np.zeros((count, 4, 4), "uint8"),
        corners=np.array([(0, index) for index in range(count)]),
        owner=np.arange(full),
        boxes=np.tile([1.0, 1, 2, 2], (full, 1)),
    )


def test_the_training_call(calls, tmp_path):
    scene_file(tmp_path)
    work = tmp_path / "work"
    output = finder.train(tmp_path, ["s"], work, 10, seed=3)
    assert calls == [
        ("open", {}),
        (
            "train",
            {
                "dataset_dir": str(work / "tiles"),
                "output_dir": str(work / "output"),
                "epochs": 10,
                "batch_size": 16,
                "grad_accum_steps": 1,
                "num_workers": 6,
                "seed": 3,
                "lr": 1e-4,
                "lr_encoder": 1.5 * 1e-4,
                "multi_scale": False,
                "scale_jitter": False,
                "aug_config": {
                    "HorizontalFlip": {"p": 0.5},
                    "RandomBrightnessContrast": {
                        "brightness_limit": 0.15,
                        "contrast_limit": 0.2,
                        "p": 0.5,
                    },
                    "GaussianBlur": {"blur_limit": (3, 7), "p": 0.3},
                },
                "tensorboard": False,
                "progress_bar": None,
                "early_stopping": False,
                "checkpoint_interval": 1,
                "eval_interval": 10,
            },
        ),
        ("keep", output),
    ]


def test_the_cosine_schedule_lets_the_rate_fall(calls, tmp_path):
    scene_file(tmp_path)
    finder.train(tmp_path, ["s"], tmp_path / "work", 3, schedule="cosine")
    settings = calls[1][1]
    assert settings["lr_scheduler"] == "cosine"
    assert settings["lr_scheduler_kwargs"] == {"min_factor": 0.05}


def test_every_tile_trains_and_one_batch_stands_for_validation(calls, tmp_path):
    scene_file(tmp_path)
    finder.train(tmp_path, ["s"], tmp_path / "work", 3)
    tiles = tmp_path / "work" / "tiles"
    content = json.loads((tiles / "train" / "_annotations.coco.json").read_text())
    assert len(content["images"]) == len(list((tiles / "train").glob("*.png"))) == 24
    assert len(list((tiles / "valid").glob("*.png"))) == finder.TRAIN_BATCH


def test_an_unknown_schedule_is_refused(tmp_path):
    with pytest.raises(ValueError):
        finder.train(tmp_path, [], tmp_path, 1, schedule="linear")


def test_open_model_loads_the_weights(calls, tmp_path):
    finder.open_model(tmp_path / "w.pth")
    assert calls == [("open", {"pretrain_weights": str(tmp_path / "w.pth")})]
