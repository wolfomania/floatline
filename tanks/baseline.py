"""The simple rival: look for a bright arc facing the satellite around a dark disc."""

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

RADII = np.arange(8.0, 46.0, 3.0)
ARC_HALF_ANGLE = 60
ARC_WIDTH = 1.5
MIN_SCORE = 0.15
MIN_PICTURE = 0.5


def template(radius: float) -> np.ndarray:
    reach = int(np.ceil(radius + 2 * ARC_WIDTH))
    rows, cols = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    gap = np.hypot(rows, cols)
    facing = np.degrees(np.abs(np.arctan2(cols, -rows))) <= ARC_HALF_ANGLE
    arc = (np.abs(gap - radius) <= ARC_WIDTH) & facing
    disc = gap < radius - 2 * ARC_WIDTH
    return arc / arc.sum() - disc / disc.sum()


def search(image: np.ndarray, pixel: float) -> pd.DataFrame:
    filled = image > 0
    columns = ["row", "col", "radius", "score"]
    if filled.mean() < 0.01:
        return pd.DataFrame(columns=columns)
    typical = np.median(image[filled])
    flat = np.where(filled, image, typical).astype("float32")
    flat = (flat - typical) / np.std(flat)
    layers = np.stack(
        [fftconvolve(flat, template(r / pixel)[::-1, ::-1], mode="same") for r in RADII]
    ).astype("float32")
    best = layers.max(0)
    rows, cols, sizes, scores = [], [], [], []
    peaks = (best == maximum_filter(best, size=round(RADII[0] / pixel))) & (best > MIN_SCORE)
    for row, col in np.argwhere(peaks & filled):
        rows.append(row)
        cols.append(col)
        sizes.append(RADII[layers[:, row, col].argmax()] / pixel)
        scores.append(best[row, col])
    table = pd.DataFrame(dict(zip(columns, (rows, cols, sizes, scores), strict=True)))
    return keep_strongest(table)


def keep_strongest(table: pd.DataFrame) -> pd.DataFrame:
    ordered = table.sort_values("score", ascending=False, ignore_index=True)
    places = ordered[["row", "col"]].to_numpy(float)
    radius = ordered["radius"].to_numpy(float)
    alive = np.ones(len(ordered), bool)
    for index in range(len(ordered)):
        if alive[index]:
            gap = np.hypot(*(places - places[index]).T)
            alive &= (gap > np.maximum(radius, radius[index])) | (np.arange(len(ordered)) <= index)
    return ordered[alive].reset_index(drop=True)
