"""Which port is used for what, and the rule that keeps training away from testing."""

from itertools import combinations

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
MIN_GAP_KM = 50.0


def distance_km(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    lon_a, lat_a, lon_b, lat_b = np.radians([lon_a, lat_a, lon_b, lat_b])
    half = (
        np.sin((lat_b - lat_a) / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2) ** 2
    )
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half)))


def check_split(scenes: pd.DataFrame) -> None:
    for a, b in combinations(scenes.itertuples(), 2):
        gap = distance_km(a.lon, a.lat, b.lon, b.lat)
        if a.role != b.role and gap < MIN_GAP_KM:
            raise ValueError(
                f"{a.port} ({a.role}) and {b.port} ({b.role}) are only {gap:.0f} km apart"
            )
