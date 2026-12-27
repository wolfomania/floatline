"""Tank wall, roof and ground height from half-metre laser surface tiles."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

CELL = 0.5
MARGIN = 20.0
OPEN_BY = 1.0
SECTORS = 36
NO_DATA_ABOVE = 1000.0


def sectors(surface: np.ndarray, gap: np.ndarray, low: float, high: float) -> np.ndarray:
    rows, cols = np.nonzero((gap >= low) & (gap <= high) & np.isfinite(surface))
    middle = (np.array(surface.shape) - 1) / 2
    angle = np.arctan2(rows - middle[0], cols - middle[1])
    part = ((angle + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    values = surface[rows, cols]
    return np.array([values[part == index].max() for index in np.unique(part)])


def read_tank(surface: np.ndarray, radius: float) -> dict:
    middle = (np.array(surface.shape) - 1) / 2
    rows, cols = np.indices(surface.shape)
    gap = np.hypot(rows - middle[0], cols - middle[1]) * CELL
    ground = np.nanpercentile(surface[(gap > radius + 3) & (gap < radius + 15)], 20)
    rim = np.median(sectors(surface, gap, radius - 1.5, radius + 1.5))
    edge = np.nanmedian(surface[(gap > 0.6 * radius) & (gap < 0.85 * radius)])
    return {
        "ground": float(ground),
        "wall": float(rim - ground),
        "roof": float(edge - ground),
        "is_floating": bool(rim - edge > OPEN_BY),
    }


class Survey:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.tile = lru_cache(maxsize=16)(self._tile)

    def _tile(self, column: int, row: int) -> np.ndarray:
        path = self.folder / f"{column}000_{row}000.tif"
        if not path.exists():
            return np.full((2000, 2000), np.nan, "float32")
        with rasterio.open(path) as source:
            heights = source.read(1)
        return np.where(np.abs(heights) > NO_DATA_ABOVE, np.nan, heights)

    def around(self, lon: float, lat: float, radius: float) -> np.ndarray:
        (x,), (y,) = transform("EPSG:4326", "EPSG:28992", [lon], [lat])
        reach = int(np.ceil((radius + MARGIN) / CELL))
        steps = np.arange(-reach, reach + 1) * CELL
        xx, yy = np.meshgrid(x + steps, y - steps)
        surface = np.full(xx.shape, np.nan)
        for column in np.unique(xx // 1000).astype(int):
            for row in np.unique(yy // 1000).astype(int):
                here = (xx // 1000 == column) & (yy // 1000 == row)
                col = ((xx[here] - column * 1000) / CELL).astype(int)
                line = ((1000 * (row + 1) - yy[here]) / CELL).astype(int).clip(0, 1999)
                surface[here] = self.tile(column, row)[line, col]
        return surface
