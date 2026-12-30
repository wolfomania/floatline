"""The simple rival: look for a bright arc facing the satellite around a dark disc.

python -m study.baseline FOLDER OUT.csv searches the redrawn images of a folder.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from tanks.render import PIXEL

RADII = np.arange(8.0, 46.0, 3.0)
ARC_HALF_ANGLE = 60
ARC_WIDTH = 1.5
MIN_SCORE = 0.15
BLOCK = 4096
STRIP = 512


def template(radius: float) -> np.ndarray:
    reach = int(np.ceil(radius + 2 * ARC_WIDTH))
    rows, cols = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    gap = np.hypot(rows, cols)
    facing = np.degrees(np.abs(np.arctan2(cols, -rows))) <= ARC_HALF_ANGLE
    arc = (np.abs(gap - radius) <= ARC_WIDTH) & facing
    disc = gap < radius - 2 * ARC_WIDTH
    return arc / arc.sum() - disc / disc.sum()


def spread(image: np.ndarray, filled: np.ndarray, typical: float) -> np.float32:
    """Standard deviation of the picture with its empty part filled, a few rows at a time."""
    total = square = 0.0
    for top in range(0, len(image), STRIP):
        rows = slice(top, top + STRIP)
        part = np.where(filled[rows], image[rows], typical).astype("float32").astype("float64")
        total, square = total + part.sum(), square + np.square(part).sum()
    mean = total / image.size
    return np.float32(np.sqrt(square / image.size - mean**2))


def correlate(flat: np.ndarray, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    best, which = np.full(flat.shape, -np.inf, "float32"), np.zeros(flat.shape, "uint8")
    for index, radius in enumerate(RADII):
        layer = fftconvolve(flat, template(radius / pixel)[::-1, ::-1], mode="same")
        layer = layer.astype("float32")
        which[layer > best] = index
        np.maximum(best, layer, out=best)
    return best, which


def search(image: np.ndarray, pixel: float) -> pd.DataFrame:
    """Block by block, so that a whole port fits in memory."""
    filled = image > 0
    columns = ["row", "col", "radius", "score"]
    if filled.mean() < 0.01:
        return pd.DataFrame(columns=columns)
    typical = np.median(image[filled])
    scale = spread(image, filled, typical)
    window = round(RADII[0] / pixel)
    margin = int(np.ceil(RADII[-1] / pixel + 2 * ARC_WIDTH)) + window
    found = [np.empty((0, 4))]
    for top, left in product(*(range(0, side, BLOCK) for side in image.shape)):
        if not filled[top : top + BLOCK, left : left + BLOCK].any():
            continue
        first_row, first_col = max(top - margin, 0), max(left - margin, 0)
        outer = (
            slice(first_row, top + BLOCK + margin),
            slice(first_col, left + BLOCK + margin),
        )
        flat = np.where(filled[outer], image[outer], typical).astype("float32")
        best, which = correlate((flat - typical) / scale, pixel)
        peaks = (best == maximum_filter(best, size=window)) & (best > MIN_SCORE)
        rows, cols = np.nonzero(peaks & filled[outer])
        inside = (rows + first_row >= top) & (rows + first_row < top + BLOCK)
        inside &= (cols + first_col >= left) & (cols + first_col < left + BLOCK)
        rows, cols = rows[inside], cols[inside]
        sizes = RADII[which[rows, cols]] / pixel
        found.append(np.column_stack([rows + first_row, cols + first_col, sizes, best[rows, cols]]))
    every = np.concatenate(found)
    every = every[np.lexsort((every[:, 1], every[:, 0]))]
    table = pd.DataFrame(every, columns=columns)
    table = table.astype({"row": int, "col": int, "score": "float32"})
    return keep_strongest(table)


def keep_strongest(table: pd.DataFrame) -> pd.DataFrame:
    ordered = table.sort_values("score", ascending=False, ignore_index=True)
    places = ordered[["row", "col"]].to_numpy(float)
    radius = ordered["radius"].to_numpy(float)
    alive = np.ones(len(ordered), bool)
    tree = cKDTree(places.reshape(-1, 2))
    reach = radius.max(initial=0)
    for index in range(len(ordered)):
        if alive[index]:
            near = np.array(tree.query_ball_point(places[index], reach + 1), int)
            near = near[near > index]
            gap = np.hypot(*(places[near] - places[index]).T)
            alive[near[gap <= np.maximum(radius[near], radius[index])]] = False
    return ordered[alive].reset_index(drop=True)


def of_image(path: Path, pixel: float = PIXEL) -> pd.DataFrame:
    """Search at half the resolution and give the circles in pixels of the whole image."""
    with rasterio.open(path) as source:
        half = (source.height // 2, source.width // 2)
        image = source.read(1, out_shape=half, resampling=Resampling.average)
    finds = search(image, 2 * pixel)
    finds[["row", "col", "radius"]] *= 2
    return finds.round(3).assign(scene=path.stem)[["scene", "row", "col", "radius", "score"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="folder of redrawn images")
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    found = [of_image(path) for path in sorted(options.images.glob("*.tif"))]
    pd.concat(found, ignore_index=True).to_csv(options.out, index=False)


if __name__ == "__main__":
    main()
