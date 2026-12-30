"""The distance that keeps training ports away from test ports."""

import numpy as np

EARTH_RADIUS_KM = 6371.0
MIN_GAP_KM = 50.0


def distance_km(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    lon_a, lat_a, lon_b, lat_b = np.radians([lon_a, lat_a, lon_b, lat_b])
    half = (
        np.sin((lat_b - lat_a) / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2) ** 2
    )
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half)))
