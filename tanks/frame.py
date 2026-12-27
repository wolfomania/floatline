"""A flat metre grid over one radar image, turned so the satellite is always at the top."""

from dataclasses import asdict, dataclass

import numpy as np
from rasterio.warp import transform


@dataclass(frozen=True)
class Frame:
    lon: float
    lat: float
    bearing: float
    layover: float
    size: int
    pixel: float

    @property
    def plane(self) -> str:
        return f"+proj=aeqd +lon_0={self.lon} +lat_0={self.lat} +datum=WGS84 +units=m"

    def to_pixel(self, lon, lat):
        shape = np.shape(lon)
        flat = transform("EPSG:4326", self.plane, np.ravel(lon), np.ravel(lat))
        east, north = (np.reshape(values, shape) for values in flat)
        angle = np.radians(self.bearing)
        towards = east * np.sin(angle) + north * np.cos(angle)
        across = east * np.cos(angle) - north * np.sin(angle)
        half = self.size / 2
        return half - towards / self.pixel, half + across / self.pixel

    def to_world(self, row, col):
        half = self.size / 2
        towards = (half - np.asarray(row, float)) * self.pixel
        across = (np.asarray(col, float) - half) * self.pixel
        angle = np.radians(self.bearing)
        east = towards * np.sin(angle) + across * np.cos(angle)
        north = towards * np.cos(angle) - across * np.sin(angle)
        flat = transform(self.plane, "EPSG:4326", np.ravel(east), np.ravel(north))
        return tuple(np.reshape(values, np.shape(east)) for values in flat)

    def box(self, lon, lat, diameter, height):
        row, col = self.to_pixel(lon, lat)
        radius = diameter / 2 / self.pixel
        lift = height * self.layover / self.pixel
        return col - radius, row - radius - lift, col + radius, row + radius

    def as_dict(self) -> dict:
        return asdict(self)
