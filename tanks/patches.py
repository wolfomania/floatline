"""Close-ups of single tanks at full detail, base in the middle, satellite at the top."""

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.transform import RPCTransformer

from tanks.frame import Frame
from tanks.render import KNOTS, ground_pixel, look, project, sample
from tanks.terrain import Ground

SIZE = 721
PIXEL = 0.25
THREADS = 8

os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("VSI_CACHE", "TRUE")


def patch(source, transformer, lon, lat, height, size: int = SIZE, pixel: float = PIXEL):
    bearing, layover = look(transformer, lon, lat, height)
    frame = Frame(lon, lat, bearing, layover, size, pixel)
    steps = np.linspace(0, size, KNOTS)
    lons, lats = frame.to_world(*np.meshgrid(steps, steps, indexing="ij"))
    coarse = project(transformer, lons, lats, height)
    fine = (np.arange(size) + 0.5) * (KNOTS - 1) / size
    low = np.floor(fine).astype(int)
    share = fine - low
    grid = coarse[:, low] * (1 - share)[:, None] + coarse[:, low + 1] * share[:, None]
    grid = grid[:, :, low] * (1 - share) + grid[:, :, low + 1] * share
    factor = max(1, round(pixel / ground_pixel(transformer, frame, height)))
    return sample(source, grid, factor), layover


def cut(scene: dict, lons, lats, size: Callable[[int, float], int] = lambda index, layover: SIZE):
    """Amplitude, layover, bearing and ground height above sea level around each position.

    size gives the width of each close-up from the number of the position and its layover.
    """
    box = tuple(float(scene[side]) for side in ("west", "south", "east", "north"))
    url = scene["url"]
    path = f"/vsicurl/{url}" if url.startswith("http") else url
    ground = Ground(box)
    local = threading.local()

    def one(index: int, lon: float, lat: float):
        if not hasattr(local, "source"):
            local.source = rasterio.open(path)
            local.transformer = RPCTransformer(local.source.rpcs)
        height = float(ground(lon, lat))
        bearing, layover = look(local.transformer, lon, lat, height)
        width = size(index, layover)
        amplitude, _ = patch(local.source, local.transformer, lon, lat, height, width)
        return amplitude, layover, bearing, height - ground.geoid

    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(one, range(len(lons)), lons, lats))
