import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_finder", ROOT / "train" / "finder.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_the_model_is_taken_from_the_run_table_even_when_switched_off():
    model = script.model_of("FINAL_s0_all")

    assert (model["group"], model["schedule"], model["epochs"]) == ("all", "cosine", 3)
    with pytest.raises(SystemExit, match="NONE"):
        script.model_of("NONE")


def test_missing_tiles_stop_the_run_before_training(tmp_path):
    (tmp_path / "ICEYE_1.npz").write_bytes(b"")

    with pytest.raises(SystemExit) as stop:
        script.check_tiles(tmp_path, ["ICEYE_1", "UMBRA_2"])

    assert str(stop.value) == f"no tiles in {tmp_path} for UMBRA_2"
