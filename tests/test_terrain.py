import numpy as np
import pytest
import rasterio

from tanks import terrain


@pytest.mark.parametrize(
    ("lon", "lat", "name"),
    [
        (4.15, 51.95, "Copernicus_DSM_COG_10_N51_00_E004_00_DEM"),
        (-118.2, 33.7, "Copernicus_DSM_COG_10_N33_00_W119_00_DEM"),
        (15.05, -22.5, "Copernicus_DSM_COG_10_S23_00_E015_00_DEM"),
    ],
)
def test_tile_names_use_the_south_west_corner(lon, lat, name):
    assert terrain.tile_name(lon, lat) == name


def flat_ground(level):
    ground = object.__new__(terrain.Ground)
    ground.heights = np.full((5, 5), level)
    ground.transform = rasterio.Affine(0.1, 0, 4, 0, -0.1, 52)
    ground.geoid = 40.0
    return ground


@pytest.mark.parametrize("shape", [(), (3,), (2, 2)])
def test_ground_keeps_the_shape_it_is_asked_for(shape):
    heights = flat_ground(2.0)(np.full(shape, 4.2), np.full(shape, 51.8))
    assert np.shape(heights) == shape
    assert heights == pytest.approx(42.0)
