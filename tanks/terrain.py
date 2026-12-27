"""Ground height above the ellipsoid from the Copernicus elevation model and the EGM2008 geoid."""

import os

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates, percentile_filter

COPERNICUS = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
GEOID = "/vsicurl/https://cdn.proj.org/us_nga_egm08_25.tif"
GROUND_PERCENTILE = 20
GROUND_WINDOW = 15
MARGIN = 0.01

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")


def tile_name(lon: float, lat: float) -> str:
    south, west = int(np.floor(lat)), int(np.floor(lon))
    lat_part = f"{'N' if south >= 0 else 'S'}{abs(south):02d}_00"
    lon_part = f"{'E' if west >= 0 else 'W'}{abs(west):03d}_00"
    return f"Copernicus_DSM_COG_10_{lat_part}_{lon_part}_DEM"


def geoid_height(lon: float, lat: float) -> float:
    with rasterio.open(GEOID) as source:
        return float(next(source.sample([(lon, lat)]))[0])


def elevation(box: tuple[float, float, float, float]):
    lon, lat = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    wide = (box[0] - MARGIN, box[1] - MARGIN, box[2] + MARGIN, box[3] + MARGIN)
    with rasterio.open(COPERNICUS.format(name=tile_name(lon, lat))) as source:
        window = from_bounds(*wide, source.transform).round_offsets().round_lengths()
        heights = source.read(1, window=window, boundless=True, fill_value=0)
        return heights, source.window_transform(window)


class Ground:
    def __init__(self, box: tuple[float, float, float, float]):
        heights, self.transform = elevation(box)
        self.heights = percentile_filter(heights, GROUND_PERCENTILE, size=GROUND_WINDOW)
        self.geoid = geoid_height((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def __call__(self, lon, lat):
        col, row = ~self.transform * (np.ravel(lon), np.ravel(lat))
        sampled = map_coordinates(self.heights, [row - 0.5, col - 0.5], order=1, mode="nearest")
        return np.reshape(sampled, np.shape(lon)) + self.geoid
