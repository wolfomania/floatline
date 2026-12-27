"""Redraw a radar image on the common frame: half-metre pixels, satellite at the top."""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import RPCTransformer
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

from tanks.frame import Frame

PIXEL = 0.5
BLOCK = 2048
KNOTS = 33
PROBE_HEIGHT = 50.0
DARKEST, BRIGHTEST = -3.0, 6.0
NOISE_PERCENTILE = 1
BYTES_PER_DOUBLING = 254 / (BRIGHTEST - DARKEST)

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

GroundHeight = Callable[[np.ndarray, np.ndarray], np.ndarray]


def project(transformer: RPCTransformer, lon, lat, height) -> np.ndarray:
    shape = np.shape(lon)
    rows, cols = transformer.rowcol(
        np.ravel(lon), np.ravel(lat), zs=np.ravel(np.broadcast_to(height, shape)), op=np.asarray
    )
    return np.array([np.reshape(rows, shape), np.reshape(cols, shape)], float)


def look(transformer: RPCTransformer, lon: float, lat: float, height: float) -> tuple[float, float]:
    flat = Frame(lon, lat, bearing=0, layover=0, size=0, pixel=1)
    lons, lats = flat.to_world([0, 0, -100], [0, 100, 0])
    origin, east, north = project(transformer, lons, lats, height).T
    raised = project(transformer, lon, lat, height + PROBE_HEIGHT)
    per_metre = np.column_stack([east - origin, north - origin]) / 100
    shift = np.linalg.solve(per_metre, raised - origin) / PROBE_HEIGHT
    return float(np.degrees(np.arctan2(*shift)) % 360), float(np.hypot(*shift))


def without_noise(amplitude: np.ndarray, floor: float) -> np.ndarray:
    return np.sqrt(np.maximum(amplitude.astype(float) ** 2 - floor**2, 0))


def brightness_range(overview: np.ndarray) -> tuple[float, float]:
    seen = overview[overview > 0]
    floor = float(np.percentile(seen, NOISE_PERCENTILE))
    return floor, float(np.median(without_noise(seen, floor)))


def to_byte(amplitude: np.ndarray, floor: float, reference: float) -> np.ndarray:
    clean = without_noise(amplitude, floor)
    level = np.log2(np.maximum(clean, reference * 2.0**DARKEST) / reference)
    scaled = 1 + BYTES_PER_DOUBLING * (level - DARKEST)
    return np.where(amplitude > 0, np.clip(scaled, 1, 255), 0).astype("uint8")


def source_grid(frame: Frame, transformer, ground: GroundHeight, row: int, col: int, size: int):
    knots = np.linspace(0, size, KNOTS)
    lon, lat = frame.to_world(*np.meshgrid(row + knots, col + knots, indexing="ij"))
    coarse = project(transformer, lon, lat, ground(lon, lat))
    fine = (np.arange(size) + 0.5) * (KNOTS - 1) / size
    steps = np.meshgrid(fine, fine, indexing="ij")
    return np.array([map_coordinates(axis, steps, order=1) for axis in coarse])


def sample(source, grid: np.ndarray, factor: int) -> np.ndarray:
    low = np.floor(grid.min((1, 2))).astype(int) - 2 * factor
    high = np.ceil(grid.max((1, 2))).astype(int) + 2 * factor
    low, high = np.maximum(low, 0), np.minimum(high, source.shape)
    if (high - low < 2 * factor).any():
        return np.zeros(grid.shape[1:], "float32")
    window = Window(low[1], low[0], high[1] - low[1], high[0] - low[0])
    shape = tuple(np.maximum((high - low) // factor, 1))
    pixels = source.read(1, window=window, out_shape=shape, resampling=Resampling.average)
    scale = np.array(shape) / (high - low)
    at = [(grid[axis] - low[axis]) * scale[axis] - 0.5 for axis in (0, 1)]
    return map_coordinates(pixels.astype("float32"), at, order=1, cval=0)


def frame_for(source, box, ground: GroundHeight, pixel: float = PIXEL) -> Frame:
    lon, lat = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    with RPCTransformer(source.rpcs) as transformer:
        bearing, layover = look(transformer, lon, lat, float(ground(lon, lat)))
    flat = Frame(lon, lat, bearing, layover, 0, 1)
    rows, cols = flat.to_pixel([box[0], box[0], box[2], box[2]], [box[1], box[3], box[1], box[3]])
    reach = max(np.abs(rows).max(), np.abs(cols).max())
    size = int(np.ceil(2 * reach / pixel / BLOCK)) * BLOCK
    return Frame(lon, lat, bearing, layover, size, pixel)


def ground_pixel(transformer, frame: Frame, height: float) -> float:
    lon, lat = frame.to_world([frame.size / 2] * 2, [frame.size / 2, frame.size / 2 + 200])
    start, end = project(transformer, lon, lat, height).T
    return 200 * frame.pixel / float(np.hypot(*(end - start)))


def render(path: str, box, ground: GroundHeight, target: Path, frame: Frame | None = None) -> Frame:
    with rasterio.open(path) as source, RPCTransformer(source.rpcs) as transformer:
        frame = frame or frame_for(source, box, ground)
        height = float(ground(frame.lon, frame.lat))
        factor = max(1, round(frame.pixel / ground_pixel(transformer, frame, height)))
        overview = source.read(1, out_shape=(1024, 1024), resampling=Resampling.average)
        floor, reference = brightness_range(overview)
        profile = {
            "driver": "GTiff",
            "width": frame.size,
            "height": frame.size,
            "count": 1,
            "dtype": "uint8",
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "nodata": 0,
        }
        with rasterio.open(target, "w", **profile) as output:
            for row in range(0, frame.size, BLOCK):
                for col in range(0, frame.size, BLOCK):
                    grid = source_grid(frame, transformer, ground, row, col, BLOCK)
                    block = to_byte(sample(source, grid, factor), floor, reference)
                    output.write(block, 1, window=Window(col, row, BLOCK, BLOCK))
    return frame
