"""Round tank outlines from OpenStreetMap, as published by Overture Maps."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from tanks.frame import Frame

WATER = {"water", "drinking_water", "rainwater", "wastewater", "sewage", "hot_water", "slurry"}
MAX_ELONGATION = 1.25
MIN_POINTS = 5
BASINS = Path(__file__).parents[1] / "data" / "water_basins.csv"
COLUMNS = ["osm_id", "lon", "lat", "diameter", "height", "content"]


def ring(wkt: str) -> np.ndarray:
    outer = re.search(r"\(\(([^()]*)\)", wkt)
    if not outer:
        return np.empty((0, 2))
    return np.array([[float(v) for v in point.split()[:2]] for point in outer[1].split(",")])


def metres(text: str | None) -> float:
    number = re.match(r"\s*(\d+(?:\.\d+)?)\s*m?\s*$", str(text))
    return float(number[1]) if number else float("nan")


def measure(points: np.ndarray) -> tuple[float, float, float] | None:
    if len(points) < MIN_POINTS:
        return None
    lon, lat = (points.min(0) + points.max(0)) / 2
    north, east = Frame(lon, lat, 0, 0, 0, 1).to_pixel(points[:, 0], points[:, 1])
    sides = np.ptp(east), np.ptp(north)
    if min(sides) <= 0 or max(sides) / min(sides) > MAX_ELONGATION:
        return None
    return lon, lat, float(np.mean(sides))


def mark_water(table: pd.DataFrame, osm_ids) -> pd.DataFrame:
    return table.assign(is_water=table["is_water"] | table["osm_id"].isin(osm_ids))


def to_table(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in features.itertuples():
        size = measure(ring(feature.wkt))
        if size is None:
            continue
        tags = dict(feature.tags) if feature.tags is not None else {}
        content = tags.get("content") or tags.get("substance") or ""
        osm_id = str(feature.rec).split("@")[0]
        rows.append((osm_id, *size, metres(tags.get("height")), content.lower()))
    table = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("osm_id")
    is_water = table["content"].isin(WATER)
    table = mark_water(table.assign(is_water=is_water), pd.read_csv(BASINS)["osm_id"])
    return table.sort_values("osm_id", ignore_index=True)


def drop_overlaps(table: pd.DataFrame) -> pd.DataFrame:
    ordered = table.sort_values("diameter", ascending=False, ignore_index=True)
    middle = Frame(ordered["lon"].mean(), ordered["lat"].mean(), 0, 0, 0, 1)
    places = np.column_stack(middle.to_pixel(ordered["lon"], ordered["lat"]))
    kept: list[int] = []
    for index, place in enumerate(places):
        gaps = np.hypot(*(places[kept] - place).T)
        if not (gaps < ordered["diameter"][kept].to_numpy() / 2).any():
            kept.append(index)
    return ordered.loc[kept].sort_values("osm_id", ignore_index=True)
