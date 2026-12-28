import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_train", ROOT / "kaggle" / "train.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_the_script_trains_on_the_images_of_the_released_weights():
    choice = json.loads((ROOT / "experiments" / "final" / "choice.json").read_text())

    chosen = script.training_images(ROOT)

    assert len(chosen["train"]) == choice["training"]["images"]
    assert chosen["valid"] == choice["training"]["validation"]


def test_the_seed_is_an_argument_and_starts_at_zero():
    assert script.read_arguments([]).seed == 0
    assert script.read_arguments(["--seed", "2"]).seed == 2


def test_missing_tiles_stop_the_run_before_training(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"")

    with pytest.raises(SystemExit, match="b"):
        script.check_tiles(tmp_path, {"train": ["a"], "valid": ["b"]})
