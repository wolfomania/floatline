"""Prepare the pictures and numbers the page shows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from tanks import patches, rings
from tanks.frame import Frame

PAGE = Path(__file__).parent
CACHE = PAGE.parent / "cache"
MAP = Frame(4.1565, 51.9425, bearing=0, layover=0, size=4096, pixel=1.0)
CROP = (0, 250, 3700, 3150)
CLOSE = (174, 424, 1874, 1624)
EXAMPLE = "w43868301"
YEARS = {
    "2024": "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP",
    "2026": "ICEYE_U14ZW3_20260817T110512Z_10328858_X61_SLEDP",
}
BLACK, WHITE = 40, 215


def tone(levels: np.ndarray) -> Image.Image:
    spread = (levels.astype(float) - BLACK) / (WHITE - BLACK)
    return Image.fromarray((255 * spread.clip(0, 1) ** 1.15).astype("uint8"))


def picture(name: str) -> Image.Image:
    with rasterio.open(CACHE / "pictures" / f"{name}.tif") as source:
        return tone(source.read(1))


def place(row, frame: pd.Series, outline: pd.Series) -> list[float]:
    view = Frame(outline.lon, outline.lat, frame.bearing, 0, patches.SIZE, patches.PIXEL)
    middle = patches.SIZE / 2
    lon, lat = view.to_world(
        middle - (row.shift_up + row.base) / patches.PIXEL,
        middle + (row.shift_side + row.side) / patches.PIXEL,
    )
    y, x = MAP.to_pixel(lon, lat)
    return [round(float(x) - CROP[0], 1), round(float(y) - CROP[1], 1)]


def main():
    frames = pd.read_csv(PAGE.parent / "data/frames.csv", index_col="scene")
    outlines = pd.read_csv(PAGE.parent / "data/tanks.csv", index_col="osm_id")
    readings = pd.read_csv(CACHE / "europoort3_read_settled.csv")
    tanks: dict[str, dict] = {}
    for year, scene in YEARS.items():
        for name, box, quality in (("harbour", CROP, 62), ("tank", CLOSE, 75)):
            target = PAGE / "assets" / f"{name}-{year}.webp"
            picture(f"{name}_{scene}").crop(box).save(target, quality=quality, method=6)
        for row in readings[readings["scene"] == scene].itertuples():
            tank = tanks.setdefault(row.osm_id, {"radius": row.radius, "wall": row.wall})
            clear = row.roof_margin >= rings.SURE_ROOF and row.wall - row.roof > rings.RIM_BAND
            tank[year] = {
                "at": place(row, frames.loc[scene], outlines.loc[row.osm_id]),
                "layover": row.layover,
                "roof": round(row.roof, 1) if clear else None,
            }
    y, x = MAP.to_pixel(outlines.lon[EXAMPLE], outlines.lat[EXAMPLE])
    story = {
        "size": [CROP[2] - CROP[0], CROP[3] - CROP[1]],
        "bearing": {year: frames.bearing[scene] for year, scene in YEARS.items()},
        "example": {
            "id": EXAMPLE,
            "at": [float(x) - CROP[0], float(y) - CROP[1]],
            "metres": [(CLOSE[2] - CLOSE[0]) / 4, (CLOSE[3] - CLOSE[1]) / 4],
        },
        "inset": rings.SHELL_INSET,
        "tanks": tanks,
    }
    (PAGE / "assets" / "story.json").write_text(json.dumps(story))


if __name__ == "__main__":
    main()
