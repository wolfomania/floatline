"""Levels of the listed Europoort tanks in both ICEYE images, for the notebook and the page.

Runs tanks.level on the public images and writes results/levels_from_list.csv. Beside each answer
it keeps the place of the listed foot ring in the close-up of the tank, in metres from its middle.

Usage: python -m study.from_list
"""

from pathlib import Path

import pandas as pd

from tanks import level

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "results" / "levels_from_list.csv"
ROOFS = {
    "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP": "top",
    "ICEYE_U14ZW3_20260817T110512Z_10328858_X61_SLEDP": "later_top",
}


def listed(tanks: pd.DataFrame, roof: str) -> pd.DataFrame:
    """The tanks with the roof type of the photo nearest to the image."""
    return tanks.assign(top=tanks[roof].fillna("unclear"))


def feet(scene: dict, tanks: pd.DataFrame) -> pd.DataFrame:
    """Where the image shows the foot of each tank whose centre comes from aerial photos."""
    known = tanks[tanks["centre_source"] == level.PHOTOS].dropna(subset=["ground", "rim"])
    seen = list(level._close_ups(scene, known))
    up, side = level._shift(seen)
    rows = [
        {
            "osm_id": tanks.at[index, "osm_id"],
            "foot_up": up + place["up"],
            "foot_side": side + place["side"],
            "layover": place["layover"],
        }
        for index, _, place in seen
    ]
    return pd.DataFrame(rows)


def answers(scene: dict, tanks: pd.DataFrame) -> pd.DataFrame:
    sizes = tanks[["osm_id", "top", "radius"]].assign(wall=tanks["rim"] - tanks["ground"])
    table = sizes.merge(level.read(scene, tanks), on="osm_id")
    table.insert(0, "scene", scene["scene"])
    return table.merge(feet(scene, tanks), on="osm_id", how="left").round(3)


def main():
    scenes = pd.read_csv(ROOT / "data" / "scenes.csv").set_index("scene", drop=False)
    tanks = pd.read_csv(ROOT / "data" / "tank_list_rotterdam.csv")
    tanks = tanks[tanks["port"] == "Europoort"].reset_index(drop=True)
    tables = [
        answers(scenes.loc[name].to_dict(), listed(tanks, roof)) for name, roof in ROOFS.items()
    ]
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(TARGET, index=False)
    print(table.groupby(["scene", "top", "status"]).size().to_string())


if __name__ == "__main__":
    main()
