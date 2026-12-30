from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tanks import level, patches

ROOT = Path(__file__).resolve().parent.parent
SCENE = "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP"


def scene() -> dict:
    scenes = pd.read_csv(ROOT / "data" / "scenes.csv").set_index("scene", drop=False)
    return scenes.loc[SCENE].to_dict()


def tank_list() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "tank_list_rotterdam.csv")


@pytest.fixture
def saved(monkeypatch) -> pd.DataFrame:
    """Serve the close-ups saved from the test image and give the rows of their tanks."""
    with np.load(Path(__file__).parent / "data_level.npz") as z:
        stored = {key: z[key] for key in z.files}
    tanks = tank_list().set_index("osm_id", drop=False).loc[stored["osm_id"]]
    amplitude = np.where(stored["picture"] > 0, np.exp((stored["picture"] + 0.5 - 100) / 20), 0)
    cuts = list(zip(amplitude, stored["layover"], stored["bearing"], stored["ground"], strict=True))
    monkeypatch.setattr(patches, "cut", lambda scene, lons, lats: cuts)
    return tanks.reset_index(drop=True)


def test_the_saved_close_ups_give_the_levels_of_the_test(saved):
    answer = level.read(scene(), saved).set_index("osm_id")
    checked = pd.read_csv(ROOT / "results" / "level_check.csv")
    test = checked[(checked["image"] == SCENE) & checked["osm_id"].isin(answer.index)]
    test = test.set_index("osm_id").loc[answer.index]

    assert (answer["status"] == "level").all()
    assert answer["level"].to_numpy() == pytest.approx(test["level_new"].to_numpy(), abs=1e-9)
    assert answer["clearness"].to_numpy() == pytest.approx(
        test["clearness_new"].to_numpy(), abs=1e-6
    )


def test_a_closed_roof_gets_no_level(saved):
    saved.loc[0, "top"] = "closed"

    answer = level.read(scene(), saved)

    assert answer.loc[0, "status"] == "closed roof"
    assert np.isnan(answer.loc[0, "level"])


def test_a_tank_without_measured_geometry_cannot_be_read():
    tanks = tank_list()
    mapped = tanks[(tanks["centre_source"] != level.PHOTOS) & (tanks["top"] == "open")]

    answer = level.read(scene(), mapped)

    assert set(answer["status"]) == {"cannot be read"}


def test_an_slea_image_gives_no_level_and_still_names_the_closed_roofs():
    tanks = tank_list()

    answer = level.read(scene() | {"mode": "SLEA"}, tanks)

    closed = tanks["top"] == "closed"
    assert set(answer.loc[closed, "status"]) == {"closed roof"}
    assert set(answer.loc[~closed, "status"]) == {"cannot be read"}
    assert answer["level"].isna().all()
