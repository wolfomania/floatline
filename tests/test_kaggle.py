import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_train", ROOT / "kaggle" / "train.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_the_model_is_taken_from_the_run_table_even_when_switched_off():
    model = script.model_of("FINAL_s0_all")

    assert (model["group"], model["schedule"], model["epochs"]) == ("all", "cosine", 3)
    with pytest.raises(SystemExit, match="NONE"):
        script.model_of("NONE")


def test_missing_tiles_stop_the_run_before_training(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"")

    with pytest.raises(SystemExit, match="b"):
        script.check_tiles(tmp_path, ["a", "b"])
