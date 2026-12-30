"""Oil level of open tanks from one radar image and a tank list with measured geometry.

The list gives centre, radius, ground and rim height of each tank. One shift of the image puts
the foot and top rings of all tanks in place. The roof ring then has one unknown, its height.
"""

import numpy as np
import pandas as pd

from tanks import patches, rings

PHOTOS = "aerial photos"
NO_ROOF_MODE = "SLEA"
SHIFT_UP = np.arange(-20.0, 20.1, 0.25)
SHIFT_SIDE = np.arange(-10.0, 10.1, 0.25)
ROOF_INSET = 0.5
SURE = 0.2
MIN_SEEN = 0.9
HEIGHT_STEP = 0.1


def read(scene: dict, tanks: pd.DataFrame) -> pd.DataFrame:
    """Level of every listed tank in one image of data/scenes.csv.

    Gives the level above the ground in metres, its share of the wall height, how far the roof
    ring leads any other ring, and a status: "level", "cannot be read" or "closed roof".
    """
    answer = tanks[["osm_id"]].assign(
        level=np.nan, share=np.nan, clearness=np.nan, status="cannot be read"
    )
    answer.loc[tanks["top"] == "closed", "status"] = "closed roof"
    if scene["mode"] == NO_ROOF_MODE:
        return answer
    known = tanks[
        (tanks["centre_source"] == PHOTOS)
        & tanks["map_lon"].between(float(scene["west"]), float(scene["east"]))
        & tanks["map_lat"].between(float(scene["south"]), float(scene["north"]))
    ].dropna(subset=["ground", "rim"])
    if known.empty:
        return answer
    seen = list(_close_ups(scene, known))
    if not seen:
        return answer
    up, side = _shift(seen)
    for index, picture, tank in seen:
        heights = np.arange(rings.LOWEST_ROOF, tank["wall"] - rings.RIM_GAP, HEIGHT_STEP)
        if answer.at[index, "status"] == "closed roof" or not len(heights):
            continue
        ups = up + tank["up"] + tank["layover"] * heights
        radius = tank["radius"] - ROOF_INSET
        bright = rings.arc(picture, radius, ups, [side + tank["side"]], -1)[:, 0]
        best = int(bright.argmax())
        clearness = rings.lead(bright, heights, best)
        answer.at[index, "clearness"] = clearness
        if clearness >= SURE and tank["wall"] - heights[best] > rings.RIM_BAND:
            answer.at[index, "level"] = heights[best]
            answer.at[index, "share"] = heights[best] / tank["wall"]
            answer.at[index, "status"] = "level"
    return answer


def _rounded(amplitude: np.ndarray) -> np.ndarray:
    """Keep one byte of log amplitude, the precision the reader was tested at."""
    stored = np.clip(np.log(np.maximum(amplitude, 1e-3)) * 20 + 100, 1, 255)
    stored = np.where(amplitude > 0, stored, 0).astype("uint8")
    return np.where(stored > 0, np.exp((stored.astype("float32") - 100) / 20), 0).astype("float32")


def _close_ups(scene: dict, tanks: pd.DataFrame):
    """Picture of each tank that the image shows, and where its listed foot falls in it."""
    cuts = patches.cut(scene, tanks["map_lon"].tolist(), tanks["map_lat"].tolist())
    for (index, tank), (amplitude, layover, bearing, ground) in zip(
        tanks.iterrows(), cuts, strict=True
    ):
        amplitude = _rounded(amplitude)
        if (amplitude > 0).mean() <= MIN_SEEN:
            continue
        angle = np.radians(bearing)
        east = (tank["lon"] - tank["map_lon"]) * 111320 * np.cos(np.radians(tank["map_lat"]))
        north = (tank["lat"] - tank["map_lat"]) * 111250
        place = {
            "up": east * np.sin(angle)
            + north * np.cos(angle)
            + layover * (tank["ground"] - ground),
            "side": east * np.cos(angle) - north * np.sin(angle),
            "radius": tank["radius"],
            "wall": tank["rim"] - tank["ground"],
            "layover": layover,
        }
        yield index, rings.contrast(amplitude), place


def _shift(seen: list) -> tuple[float, float]:
    """The one shift that puts all foot and top rings on their bright arcs."""
    total = 0
    for _, picture, tank in seen:
        foot = SHIFT_UP + tank["up"]
        top = foot + tank["layover"] * tank["wall"]
        side = SHIFT_SIDE + tank["side"]
        total = (
            total
            + rings.arc(picture, tank["radius"] + 0.5, foot, side, 1)
            + 0.7 * rings.arc(picture, tank["radius"] + 0.5, top, side, 1)
            + 0.5 * rings.arc(picture, tank["radius"], top, side, -1)
        )
    up, side = np.unravel_index(total.argmax(), total.shape)
    return float(SHIFT_UP[up]), float(SHIFT_SIDE[side])
