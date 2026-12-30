import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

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


class FakeAnswer:
    def __init__(self, boxes, scores):
        self.xyxy = np.array(boxes, float).reshape(-1, 4)
        self.confidence = np.array(scores, float)


@pytest.fixture
def calls(monkeypatch):
    made = []

    def fake(name):
        class Model:
            def __init__(self, **settings):
                made.append((name, "open", settings))

            def train(self, **settings):
                made.append((name, "train", settings))

            def inference(self, **settings):
                return self

        return Model

    module = types.SimpleNamespace(RFDETRMedium=fake("medium"), RFDETRLarge=fake("large"))
    monkeypatch.setitem(sys.modules, "rfdetr", module)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="float16"))
    return made


def scene_file(folder, full=4, empty=4):
    count = full + empty
    np.savez(
        folder / "s.npz",
        pixels=np.zeros((count, 4, 4), "uint8"),
        corners=np.array([(0, index) for index in range(count)]),
        owner=np.arange(full),
        boxes=np.tile([1.0, 1, 2, 2], (full, 1)),
    )
    return folder / "s.npz"


def run(tmp_path, **settings):
    scene_file(tmp_path)
    chosen = {"train": ["s"], "valid": ["s"]}
    finder.train(tmp_path, chosen, tmp_path / "work", seed=3, **settings)


def test_the_default_recipe_gives_the_same_training_call(calls, tmp_path):
    run(tmp_path)
    work = tmp_path / "work"
    assert calls == [
        ("medium", "open", {}),
        (
            "medium",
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
                "early_stopping": True,
                "early_stopping_patience": 3,
                "tensorboard": False,
                "progress_bar": None,
            },
        ),
    ]


@pytest.mark.parametrize(
    ("change", "name", "value"),
    [
        ({"augmentation": {}}, "aug_config", {}),
        ({"multi_scale": True}, "multi_scale", True),
        ({"scale_jitter": True}, "scale_jitter", True),
        ({"batch_size": 8}, "batch_size", 8),
        ({"grad_accum_steps": 2}, "grad_accum_steps", 2),
    ],
)
def test_a_recipe_changes_one_training_setting(calls, tmp_path, change, name, value):
    run(tmp_path)
    usual = calls[-1][2]
    calls.clear()
    run(tmp_path, recipe=finder.Recipe(**change))
    assert calls[0] == ("medium", "open", {})
    assert calls[1][2] == {**usual, name: value}


@pytest.mark.parametrize(
    ("change", "name", "settings"),
    [
        ({"freeze_encoder": True}, "medium", {"freeze_encoder": True}),
        ({"resolution": 640}, "medium", {"resolution": 640}),
        ({"size": "large"}, "large", {}),
        ({"size": "large", "resolution": 576}, "large", {"resolution": 576}),
    ],
)
def test_a_recipe_changes_the_model(calls, tmp_path, change, name, settings):
    run(tmp_path, recipe=finder.Recipe(**change))
    assert calls[0] == (name, "open", settings)


@pytest.mark.parametrize(
    "change",
    [
        {"size": "huge"},
        {"resolution": 600},
        {"empty_share": 2.0},
        {"empty_share": -0.1},
        {"iceye_share": 1.5},
        {"iceye_share": -0.1},
        {"iceye_share": 0.5, "iceye_only": True},
        {"umbra_slope": 0.0},
        {"umbra_slope": 1.5},
        {"even_ports": True, "iceye_only": True},
        {"even_ports": True, "iceye_share": 0.5},
        {"epoch_tiles": 10},
    ],
)
def test_a_recipe_refuses_what_cannot_be_done(change):
    with pytest.raises(ValueError):
        finder.Recipe(**change)


def test_recipes_do_not_share_their_augmentation():
    finder.Recipe().augmentation["HorizontalFlip"]["p"] = 0
    assert finder.Recipe().augmentation == finder.AUGMENTATION
    assert finder.AUGMENTATION["HorizontalFlip"]["p"] == 0.5


def test_load_can_drop_empty_tiles(tmp_path):
    path = scene_file(tmp_path)
    tiles = [tile for _, tile in finder.load(path, empty_share=0.25)]
    assert [len(tile.boxes) for tile in tiles].count(1) == 4
    assert [len(tile.boxes) for tile in tiles].count(0) == 1
    assert [t.col for t in tiles] == [t.col for _, t in finder.load(path, empty_share=0.25)]
    assert len(finder.load(path, empty_share=0.0)) == 4


def test_the_share_of_empty_tiles_leaves_validation_alone(calls, tmp_path):
    run(tmp_path, recipe=finder.Recipe(empty_share=0.0))
    tiles = tmp_path / "work" / "tiles"
    assert len(list((tiles / "train").glob("*.png"))) == 4
    assert len(list((tiles / "valid").glob("*.png"))) == 8


@pytest.mark.parametrize(
    ("recipe", "name", "settings"),
    [
        (finder.Recipe(), "medium", {}),
        (finder.Recipe(freeze_encoder=True), "medium", {}),
        (finder.Recipe(size="large"), "large", {}),
        (finder.Recipe(resolution=640), "medium", {"resolution": 640}),
    ],
)
def test_open_model_builds_the_model_of_the_recipe(calls, tmp_path, recipe, name, settings):
    finder.open_model(tmp_path / "w.pth", recipe)
    assert calls == [(name, "open", {**settings, "pretrain_weights": str(tmp_path / "w.pth")})]


def test_a_box_seen_in_both_views_gets_the_mean():
    boxes, scores = finder.average_views(
        FakeAnswer([[10, 10, 30, 30]], [0.8]), FakeAnswer([[68, 10, 88, 30]], [0.4]), width=100
    )
    assert boxes.tolist() == [[11, 10, 31, 30]]
    assert scores.tolist() == pytest.approx([0.6])


def test_a_box_seen_in_one_view_gets_half_its_score():
    boxes, scores = finder.average_views(
        FakeAnswer([[10, 10, 30, 30]], [0.8]), FakeAnswer([[10, 10, 30, 30]], [0.4]), width=100
    )
    assert boxes.tolist() == [[10, 10, 30, 30], [70, 10, 90, 30]]
    assert scores.tolist() == pytest.approx([0.4, 0.2])


def test_one_box_matches_only_one_box():
    boxes, scores = finder.average_views(
        FakeAnswer([[10, 10, 30, 30], [11, 10, 31, 30]], [0.8, 0.6]),
        FakeAnswer([[70, 10, 90, 30]], [0.8]),
        width=100,
    )
    assert len(boxes) == 2
    assert scores.tolist() == pytest.approx([0.8, 0.3])


def test_views_without_boxes_stay_empty():
    boxes, scores = finder.average_views(FakeAnswer([], []), FakeAnswer([], []), width=100)
    assert boxes.shape == (0, 4)
    assert scores.shape == (0,)


class FakePictures:
    shape = (1, 3, 100, 100)

    def __init__(self, mirrored=False):
        self.mirrored = mirrored

    def flip(self, axis):
        assert axis == -1
        return FakePictures(mirrored=True)


class Seeing:
    def predict(self, pictures, threshold, include_source_image):
        box = [[70, 10, 90, 30]] if pictures.mirrored else [[10, 10, 30, 30]]
        return [FakeAnswer(box, [0.4 if pictures.mirrored else 0.8])]


def test_answers_run_the_model_once_without_flip():
    ((boxes, scores),) = finder.answers(Seeing(), FakePictures(), flip=False)
    assert boxes.tolist() == [[10, 10, 30, 30]]
    assert scores.tolist() == [0.8]


def test_answers_average_the_mirrored_tile_with_flip():
    ((boxes, scores),) = finder.answers(Seeing(), FakePictures(), flip=True)
    assert boxes.tolist() == [[10, 10, 30, 30]]
    assert scores.tolist() == pytest.approx([0.6])


def test_a_recipe_is_read_from_text_or_a_file(tmp_path):
    text = '{"size": "large", "multi_scale": true}'
    path = tmp_path / "recipe.json"
    path.write_text(text)
    wanted = finder.Recipe(size="large", multi_scale=True)
    assert finder.read_recipe(text) == finder.read_recipe(str(path)) == wanted
    assert finder.read_recipe("") == finder.Recipe()


def test_a_recipe_with_an_unknown_field_is_refused():
    with pytest.raises(TypeError):
        finder.read_recipe('{"sise": "large"}')


PORTS = {"ICEYE_a": "Houston", "big": "Antwerp", "small": "Ghent", "mid": "Lagos"}
SIZES = {"ICEYE_a": 6, "big": 20, "small": 2, "mid": 8}


def tile_pairs(sizes=SIZES):
    return [(scene, index) for scene, count in sizes.items() for index in range(count)]


def satellite_files(folder, sizes=SIZES):
    for scene, count in sizes.items():
        np.savez(
            folder / f"{scene}.npz",
            pixels=np.zeros((count, 4, 4), "uint8"),
            corners=np.array([(0, index) for index in range(count)]),
            owner=np.arange(count),
            boxes=np.tile([1.0, 1, 2, 2], (count, 1)),
        )
    return {"train": list(sizes), "valid": ["ICEYE_a", "big"]}


def per_scene(pairs):
    names = [scene.split("_copy")[0] for scene, _ in pairs]
    return {scene: names.count(scene) for scene in set(names)}


def test_balance_gives_each_satellite_half_and_draws_umbra_evenly_over_ports():
    chosen = finder.balance(tile_pairs(), 0.5, PORTS, seed=1)
    assert len(chosen) == 36
    assert per_scene(chosen) == {"ICEYE_a": 18, "big": 8, "mid": 8, "small": 2}


def test_balance_repeats_iceye_in_whole_rounds_and_a_rest():
    chosen = finder.balance(tile_pairs({**SIZES, "big": 21}), 0.5, PORTS, seed=1)
    copies = [index for scene, index in chosen if scene.startswith("ICEYE_")]
    assert len(copies) == 18
    assert {copies.count(index) for index in range(6)} == {3}
    uneven = finder.balance(tile_pairs({**SIZES, "big": 24}), 0.5, PORTS, seed=1)
    copies = [index for scene, index in uneven if scene.startswith("ICEYE_")]
    assert sorted(copies.count(index) for index in range(6)) == [3, 3, 3, 3, 4, 4]


def test_balance_follows_the_seed():
    pairs = tile_pairs()
    assert finder.balance(pairs, 0.5, PORTS, 1) == finder.balance(pairs, 0.5, PORTS, 1)
    assert finder.balance(pairs, 0.5, PORTS, 1) != finder.balance(pairs, 0.5, PORTS, 2)


def test_even_ports_show_iceye_once_and_give_each_port_the_same_share():
    chosen = finder.balance(tile_pairs(), None, PORTS, seed=1, even_ports=True)
    assert len(chosen) == 36
    assert per_scene(chosen) == {"ICEYE_a": 6, "big": 10, "mid": 10, "small": 10}
    copies = [index for scene, index in chosen if scene.startswith("ICEYE_")]
    assert len(set(copies)) == 6


def test_even_ports_can_keep_another_number_of_tiles():
    chosen = finder.balance(tile_pairs(), None, PORTS, seed=1, even_ports=True, epoch_tiles=20)
    counts = per_scene(chosen)
    assert len(chosen) == 20 and counts["ICEYE_a"] == 6
    assert sorted(counts[name] for name in ("big", "mid", "small")) == [4, 5, 5]


def test_even_ports_refuse_fewer_tiles_than_iceye_has():
    with pytest.raises(ValueError):
        finder.balance(tile_pairs(), None, PORTS, seed=1, even_ports=True, epoch_tiles=5)


def test_balance_needs_both_satellites():
    with pytest.raises(ValueError):
        finder.balance(tile_pairs({"big": 4}), 0.5, PORTS, seed=0)


def test_balanced_tiles_are_saved_under_their_own_names(calls, tmp_path):
    chosen = satellite_files(tmp_path)
    finder.train(
        tmp_path, chosen, tmp_path / "work", recipe=finder.Recipe(iceye_share=0.5), ports=PORTS
    )
    tiles = tmp_path / "work" / "tiles"
    content = json.loads((tiles / "train" / "_annotations.coco.json").read_text())
    names = [image["file_name"] for image in content["images"]]
    assert len(names) == len(set(names)) == len(list((tiles / "train").glob("*.png"))) == 36
    assert sum(name.startswith("ICEYE_") for name in names) == 18
    assert len(list((tiles / "valid").glob("*.png"))) == 26


def test_ports_come_from_the_scene_list():
    ports = finder.read_ports()
    assert all(ports.values())
    assert any(not scene.startswith("ICEYE_") for scene in ports)


def test_iceye_only_trains_on_each_iceye_tile_once(calls, tmp_path):
    chosen = satellite_files(tmp_path)
    finder.train(tmp_path, chosen, tmp_path / "work", recipe=finder.Recipe(iceye_only=True))
    tiles = tmp_path / "work" / "tiles"
    names = [path.name for path in (tiles / "train").glob("*.png")]
    assert len(names) == 6
    assert all(name.startswith("ICEYE_") for name in names)
    assert len(list((tiles / "valid").glob("*.png"))) == 26


def test_training_can_start_from_saved_weights(calls, tmp_path):
    run(tmp_path, weights=tmp_path / "w.pth", rate=1e-5)
    assert calls[0] == ("medium", "open", {"pretrain_weights": str(tmp_path / "w.pth")})
    assert calls[1][2]["lr"] == 1e-5
    assert calls[1][2]["lr_encoder"] == 1.5 * 1e-5


def test_umbra_slope_changes_only_the_bright_levels_of_umbra_training_tiles(calls, tmp_path):
    levels = np.array([[0, 1], [80, 180]], "uint8")
    for scene in ("ICEYE_a", "big"):
        np.savez(
            tmp_path / f"{scene}.npz",
            pixels=levels[None],
            corners=np.array([(0, 0)]),
            owner=np.array([0]),
            boxes=np.array([[0.0, 0, 2, 2]]),
        )
    chosen = {"train": ["ICEYE_a", "big"], "valid": ["big"]}
    finder.train(tmp_path, chosen, tmp_path / "work", recipe=finder.Recipe(umbra_slope=0.6))
    tiles = tmp_path / "work" / "tiles"

    def saved(part, scene):
        return np.array(Image.open(tiles / part / f"{scene}_0_0.png"))[..., 0].tolist()

    assert saved("train", "big") == [[0, 1], [80, 140]]
    assert saved("train", "ICEYE_a") == levels.tolist()
    assert saved("valid", "big") == levels.tolist()
    content = json.loads((tiles / "train" / "_annotations.coco.json").read_text())
    assert [a["bbox"] for a in content["annotations"]] == [[0.0, 0.0, 2.0, 2.0]] * 2


@pytest.mark.parametrize(
    ("schedule", "extra"),
    [
        ("constant", {}),
        ("cosine", {"lr_scheduler": "cosine", "lr_scheduler_kwargs": {"min_factor": 0.05}}),
    ],
)
def test_a_schedule_trains_all_epochs(calls, monkeypatch, tmp_path, schedule, extra):
    kept = []
    monkeypatch.setattr(finder, "keep_epochs", kept.append)
    scene_file(tmp_path)
    chosen = {"train": ["s"], "valid": []}
    finder.train(tmp_path, chosen, tmp_path / "work", epochs=3, schedule=schedule)
    settings = calls[-1][2]
    assert settings["early_stopping"] is False
    assert (settings["checkpoint_interval"], settings["eval_interval"]) == (1, 3)
    assert {k: settings[k] for k in extra} == extra
    assert "early_stopping_patience" not in settings
    assert len(list((tmp_path / "work" / "tiles" / "valid").glob("*.png"))) == 8
    assert kept == [tmp_path / "work" / "output"]


def test_an_unknown_schedule_is_refused(tmp_path):
    with pytest.raises(ValueError):
        finder.train(tmp_path, {"train": [], "valid": []}, tmp_path, schedule="linear")
