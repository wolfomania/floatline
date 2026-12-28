"""Prepare the pictures and numbers the page shows."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from tanks import patches, rings, score, scoring
from tanks.frame import Frame
from tanks.render import render
from tanks.terrain import Ground

PAGE = Path(__file__).parent
DATA = PAGE.parent / "data"
CACHE = PAGE.parent / "cache"
RESULTS = PAGE.parent / "results"
ASSETS = PAGE / "assets"
RUN = "mean3"
FINDS = "finds_{run}_fold0_{role}.csv"
WRONG_PER_100_KM2 = 100
MAP = Frame(4.1565, 51.9425, bearing=0, layover=0, size=4096, pixel=1.0)
CROP = (0, 250, 3700, 3150)
CLOSE = (174, 424, 1874, 1624)
CLOSE_SIZE = 2048
CLOSE_PIXEL = 0.25
LINKED = ("app.js", "draw.js", "motion.js", "style.css")
ASSET_NAMES = ["story.json"] + [
    f"{name}-{year}.webp" for name in ("harbour", "tank") for year in ("2024", "2026")
]
EXAMPLE = "w43868301"
YEARS = {
    "2024": "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP",
    "2026": "ICEYE_U14ZW3_20260817T110512Z_10328858_X61_SLEDP",
}
BLACK, WHITE = 40, 215
LAST_SIZE = 4096
LAST_PIXEL = 1.0
LAST_MARGIN = 1.15
LAST_DROP = 0.1
SCREEN = 16 / 9


def tone(levels: np.ndarray) -> Image.Image:
    spread = (levels.astype(float) - BLACK) / (WHITE - BLACK)
    return Image.fromarray((255 * spread.clip(0, 1) ** 1.15).astype("uint8"))


def picture(scene: pd.Series, name: str, view: Frame) -> Image.Image:
    source = CACHE / "pictures" / f"{name}.tif"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        box = scene[["west", "south", "east", "north"]].tolist()
        partial = source.with_suffix(".part")
        render(f"/vsicurl/{scene['url']}", box, Ground(box), partial, view)
        partial.rename(source)
    with rasterio.open(source) as image:
        return tone(image.read(1))


def place(row, frame: pd.Series, outline: pd.Series) -> list[float]:
    view = Frame(outline.lon, outline.lat, frame.bearing, 0, patches.SIZE, patches.PIXEL)
    middle = patches.SIZE / 2
    lon, lat = view.to_world(
        middle - (row.shift_up + row.base) / patches.PIXEL,
        middle + (row.shift_side + row.side) / patches.PIXEL,
    )
    y, x = MAP.to_pixel(lon, lat)
    return [round(float(x) - CROP[0], 1), round(float(y) - CROP[1], 1)]


def finds(run: str, role: str) -> pd.DataFrame:
    return scoring.load_finds(CACHE / FINDS.format(run=run, role=role))


def limit(run: str) -> float:
    places = pd.read_csv(DATA / "places.csv")
    visible = pd.read_csv(DATA / "visible.csv")
    graded = score.grade(places[places["role"] == "tune"], visible, finds(run, "tune"))
    return score.threshold(graded, WRONG_PER_100_KM2)


def sure(run: str, role: str, scene: str) -> pd.DataFrame:
    table = finds(run, role)
    return table[(table["scene"] == scene) & (table["score"] > limit(run))]


def marks(found: pd.DataFrame, frame: pd.Series, view_map: Frame, box: tuple) -> list:
    view = Frame(**frame[["lon", "lat", "bearing", "layover", "size", "pixel"]])
    y, x = view_map.to_pixel(*view.to_world(found["row"], found["col"]))
    lift = (found["bottom"] - found["top"] - 2 * found["radius"]) * view.pixel
    left, top, right, bottom = box
    table = np.column_stack([x - left, y - top, found["radius"] * view.pixel, lift])
    inside = (table[:, 0] > 0) & (table[:, 0] < right - left)
    inside &= (table[:, 1] > 0) & (table[:, 1] < bottom - top)
    return table[inside].round(1).tolist()


def fixed_roofs() -> set[str]:
    laser = pd.read_csv(RESULTS / "laser.csv")
    return set(laser.loc[(laser["area"] == "Europoort") & ~laser["floating"], "osm_id"])


def without_fixed(tanks: dict, fixed: set[str]) -> tuple[dict, int]:
    kept, excluded = {}, 0
    for name, tank in tanks.items():
        if name in fixed:
            excluded += any(tank.get(year, {}).get("roof") is not None for year in YEARS)
            tank = tank | {year: tank[year] | {"roof": None} for year in YEARS if year in tank}
        kept[name] = tank
    return kept, excluded


def litres(tank: dict, height: float) -> float:
    return rings.volume(tank["radius"], height) * 1000


def totals(tanks: dict) -> dict:
    def read(tank: dict, year: str) -> bool:
        return tank.get(year, {}).get("roof") is not None

    def filled(chosen: list, year: str) -> float:
        return sum(litres(tank, tank[year]["roof"]) for tank in chosen)

    shown = [tank for tank in tanks.values() if read(tank, "2026")]
    both = [tank for tank in shown if read(tank, "2024")]
    stored = filled(shown, "2026")
    room = sum(litres(tank, tank["wall"]) for tank in shown)
    return {
        "count": len(shown),
        "stored": stored,
        "room": room,
        "share": stored / room,
        "common": len(both),
        "before": filled(both, "2024"),
        "after": filled(both, "2026"),
    }


def harbour(run: str, frames: pd.DataFrame) -> dict:
    outlines = pd.read_csv(DATA / "tanks.csv", index_col="osm_id")
    scenes = pd.read_csv(DATA / "scenes.csv", index_col="scene")
    readings = pd.read_csv(RESULTS / "levels_europoort.csv")
    example = outlines.loc[EXAMPLE]
    tanks: dict[str, dict] = {}
    for year, scene in YEARS.items():
        bearing = frames.bearing[scene]
        close = Frame(example.lon, example.lat, bearing, 0, CLOSE_SIZE, CLOSE_PIXEL)
        for name, view, box, quality in (("harbour", MAP, CROP, 62), ("tank", close, CLOSE, 75)):
            target = ASSETS / f"{name}-{year}.webp"
            image = picture(scenes.loc[scene], f"{name}_{scene}", view)
            image.crop(box).save(target, quality=quality, method=6)
        for row in readings[readings["scene"] == scene].itertuples():
            tank = tanks.setdefault(row.osm_id, {"radius": row.radius, "wall": row.wall})
            tank[year] = {
                "at": place(row, frames.loc[scene], outlines.loc[row.osm_id]),
                "layover": row.layover,
                "roof": round(row.roof, 2) if row.shows_roof else None,
            }
    tanks, excluded = without_fixed(tanks, fixed_roofs())
    y, x = MAP.to_pixel(example.lon, example.lat)
    now = YEARS["2026"]
    return {
        "size": [CROP[2] - CROP[0], CROP[3] - CROP[1]],
        "bearing": {year: frames.bearing[scene] for year, scene in YEARS.items()},
        "example": {
            "id": EXAMPLE,
            "at": [float(x) - CROP[0], float(y) - CROP[1]],
            "metres": [(CLOSE[2] - CLOSE[0]) * CLOSE_PIXEL, (CLOSE[3] - CLOSE[1]) * CLOSE_PIXEL],
        },
        "inset": rings.SHELL_INSET,
        "ring": rings.ROOF_RING,
        "found": marks(sure(run, "check", now), frames.loc[now], MAP, CROP),
        "excluded": excluded,
        "totals": totals(tanks),
        "tanks": tanks,
    }


def version() -> str:
    names = [*LINKED, *(f"assets/{name}" for name in ASSET_NAMES)]
    content = b"".join((PAGE / name).read_bytes() for name in names)
    return hashlib.sha256(content).hexdigest()[:10]


def stamp(html: str, mark: str) -> str:
    return re.sub(r"\?v=\w*", f"?v={mark}", html)


def camera(found: list) -> dict:
    spots = np.array(found)[:, :2]
    low, high = spots.min(0), spots.max(0)
    width, height = (high - low) * LAST_MARGIN
    width = float(min(max(width, height * SCREEN), LAST_SIZE))
    x, y = (low + high) / 2
    half = np.array([width, width / SCREEN]) / 2
    x, y = np.clip([x, y + LAST_DROP * width / SCREEN], half, LAST_SIZE - half)
    return {"x": float(x), "y": float(y), "width": width, "height": width / SCREEN, "angle": 0}


def last_scene(run: str, name: str, frames: pd.DataFrame, test_opened: bool) -> None:
    scenes = pd.read_csv(DATA / "scenes.csv", index_col="scene")
    scene = scenes.loc[name]
    if scene["role"] == "test" and not test_opened:
        raise SystemExit("a scene of role test needs --test-opened")
    found = sure(run, scene["role"], name)
    if found.empty:
        raise SystemExit(f"no finds of run {run} on {name}")
    view = Frame(**frames.loc[name][["lon", "lat", "bearing", "layover", "size", "pixel"]])
    lon, lat = view.to_world(found["row"].median(), found["col"].median())
    around = Frame(float(lon), float(lat), 0, 0, LAST_SIZE, LAST_PIXEL)
    picture(scene, f"last_{name}", around).save(ASSETS / "last.webp", quality=62, method=6)
    circles = marks(found, frames.loc[name], around, (0, 0, LAST_SIZE, LAST_SIZE))
    last = {
        "port": scene["port"],
        "unseen": bool(scene["role"] == "test"),
        "size": [LAST_SIZE, LAST_SIZE],
        "bearing": float(view.bearing),
        "camera": camera(circles),
        "found": circles,
        "built": hashlib.sha256((ASSETS / "last.webp").read_bytes()).hexdigest()[:10],
    }
    (ASSETS / "last.json").write_text(json.dumps(last))


def options(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN, help="run name of the finds in cache/")
    parser.add_argument("--last", metavar="SCENE", help="scene of the last step")
    parser.add_argument("--show-last", action="store_true", help="put the last step on the page")
    parser.add_argument("--test-opened", action="store_true", help="the test ports are opened")
    chosen = parser.parse_args(arguments)
    if chosen.show_last and not chosen.last:
        parser.error("--show-last needs --last")
    return chosen


def main(arguments: list[str] | None = None):
    chosen = options(arguments)
    frames = pd.read_csv(DATA / "frames.csv", index_col="scene")
    if chosen.last:
        last_scene(chosen.run, chosen.last, frames, chosen.test_opened)
    story = harbour(chosen.run, frames) | {"last": chosen.show_last}
    (ASSETS / "story.json").write_text(json.dumps(story))
    index = PAGE / "index.html"
    index.write_text(stamp(index.read_text(), version()))


if __name__ == "__main__":
    main()
