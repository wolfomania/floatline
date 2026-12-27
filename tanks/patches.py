"""Close-ups of single tanks at full detail, base in the middle, satellite at the top."""

import numpy as np

from tanks.frame import Frame
from tanks.render import KNOTS, ground_pixel, look, project, sample

SIZE = 721
PIXEL = 0.25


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
