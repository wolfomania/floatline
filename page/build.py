"""Prepare the pictures and numbers the page shows.

python -m page.build --levels writes the tanks, their numbers and page/tank.jpg again
from results/levels_from_list.csv. Without it the pictures and circles are made again too, which
needs the boxes of the finder in cache/.
"""

import argparse
import hashlib
import json
import re
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw

from study import exam, fuse, level_check, scoring
from tanks import patches, score
from tanks.frame import Frame
from tanks.level import ROOF_INSET
from tanks.render import render
from tanks.terrain import Ground

PAGE = Path(__file__).parent
DATA = PAGE.parent / "data"
CACHE = PAGE.parent / "cache"
RESULTS = PAGE.parent / "results"
ASSETS = PAGE / "assets"
RUN = "final"
SEEDS = range(3)
DEVELOPMENT_NAMES = {"final": "final_t4"}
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
STILL = (317, 208, 1383, 808)
STILL_WIDTH, STILL_FINER = 1200, 3
ORANGE, BONE = "#ff6b2c", "#ece8e1"
PICTURE_KEYS = ("size", "bearing", "example", "found", "last")
EXAMPLE = "w43868301"
YEARS = {
    "2024": "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP",
    "2026": "ICEYE_U14ZW3_20260817T110512Z_10328858_X61_SLEDP",
}
BLACK, WHITE = 40, 215
LAST_SIZE = 4096
LAST_PIXEL = 1.0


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


def place(row, bearing: float, centre: pd.Series) -> list[float]:
    view = Frame(centre.map_lon, centre.map_lat, bearing, 0, patches.SIZE, patches.PIXEL)
    middle = patches.SIZE / 2
    lon, lat = view.to_world(
        middle - row.foot_up / patches.PIXEL, middle + row.foot_side / patches.PIXEL
    )
    y, x = MAP.to_pixel(lon, lat)
    return [round(float(x) - CROP[0], 1), round(float(y) - CROP[1], 1)]


def sources(run: str, role: str) -> list[Path]:
    name = run if role == "test" else DEVELOPMENT_NAMES.get(run, run)
    return [CACHE / f"finds_{name}_s{seed}_{role}.csv" for seed in SEEDS]


@cache
def finds(run: str, role: str) -> pd.DataFrame:
    target = CACHE / "page" / f"finds_{run}_{role}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    fuse.write(sources(run, role), target)
    return scoring.load_finds(target)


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


def unseen_result(
    found: pd.DataFrame, places: pd.DataFrame, visible: pd.DataFrame, cut: float
) -> dict:
    table = score.at_threshold(score.grade(places, visible, found), cut)
    return {
        "images": len(table),
        "tanks": int(table["tanks"].sum()),
        "found": int(table["found"].sum()),
        "wrong_per_100_km2": round(float(100 * table["wrong"].sum() / table["area_km2"].sum()), 1),
    }


def judged_real(name: str) -> pd.DataFrame:
    folder = CACHE / "exam" / "test" / "crops"
    key = pd.read_csv(folder / "key" / "key.csv")
    answers = {reader: pd.read_csv(folder / "reader" / f"answers_{reader}.csv") for reader in "ab"}
    real, _ = exam.judge(exam.joined(key, answers), list(answers))
    pooled = pd.read_csv(folder / "key" / "pool.csv")
    return pooled[pooled["group"].isin(real) & (pooled["scene"] == name)]


def view_result(tanks: pd.DataFrame, found: pd.DataFrame, real: pd.DataFrame, inside) -> dict:
    tanks, found = tanks.reset_index(drop=True), found.reset_index(drop=True)
    taken = scoring.pairs(tanks, found)
    counted = tanks["counts"].to_numpy(bool) & inside(
        tanks["row"].to_numpy(), tanks["col"].to_numpy()
    )
    gaps = np.hypot(
        found["row"].to_numpy()[:, None] - real["row"].to_numpy(),
        found["col"].to_numpy()[:, None] - real["col"].to_numpy(),
    )
    wrong = inside(found["row"].to_numpy(), found["col"].to_numpy())
    wrong &= ~np.isin(np.arange(len(found)), taken)
    wrong &= ~(gaps < found["radius"].to_numpy()[:, None]).any(axis=1)
    return {
        "tanks": int(counted.sum()),
        "found": int((counted & (taken >= 0)).sum()),
        "wrong": int(wrong.sum()),
    }


def open_tanks(levels: pd.DataFrame, centres: pd.DataFrame, bearings: dict[str, float]) -> dict:
    """The tanks with an open roof in the photos that an image shows, with their level in it."""
    tanks: dict[str, dict] = {}
    for year, scene in YEARS.items():
        rows = levels[(levels["scene"] == scene) & (levels["top"] == "open")]
        for row in rows.dropna(subset="foot_up").itertuples():
            tank = tanks.setdefault(row.osm_id, {"radius": row.radius, "wall": round(row.wall, 2)})
            tank[year] = {
                "at": place(row, bearings[year], centres.loc[row.osm_id]),
                "layover": row.layover,
                "roof": round(row.level, 2) if row.status == "level" else None,
            }
    return tanks


def litres(tank: dict, height: float) -> float:
    return float(np.pi * tank["radius"] ** 2 * height * 1000)


def numbers(tanks: dict, example: str) -> dict:
    tank = tanks[example]
    both = {
        year: {
            "roof": tank[year]["roof"],
            "share": tank[year]["roof"] / tank["wall"],
            "litres": litres(tank, tank[year]["roof"]),
        }
        for year in YEARS
    }
    shown = [tank["2026"]["roof"] for tank in tanks.values() if "2026" in tank]
    count = sum(roof is not None for roof in shown)
    return {"count": count, "open": len(shown), "wall": tank["wall"]} | both


def tested() -> dict:
    """How the levels of the 2024 image compare with aerial photos."""
    test = level_check.saved().query("set == 'test' and given_new")
    near = (test["level_new"] - test["level_photo"]).abs() < 1
    return {"levels": len(test), "within_1_m": int(near.sum())}


def level_data(frames: pd.DataFrame) -> dict:
    levels = pd.read_csv(RESULTS / "levels_from_list.csv")
    centres = pd.read_csv(DATA / "tank_list_rotterdam.csv", index_col="osm_id")
    bearings = {year: frames.bearing[scene] for year, scene in YEARS.items()}
    tanks = open_tanks(levels, centres, bearings)
    return {
        "inset": ROOF_INSET,
        "numbers": numbers(tanks, EXAMPLE) | {"test": tested()},
        "tanks": tanks,
    }


def harbour(run: str, frames: pd.DataFrame) -> dict:
    outlines = pd.read_csv(DATA / "tanks.csv", index_col="osm_id")
    scenes = pd.read_csv(DATA / "scenes.csv", index_col="scene")
    example = outlines.loc[EXAMPLE]
    for year, scene in YEARS.items():
        close = Frame(example.lon, example.lat, frames.bearing[scene], 0, CLOSE_SIZE, CLOSE_PIXEL)
        for name, view, box, quality in (("harbour", MAP, CROP, 62), ("tank", close, CLOSE, 75)):
            target = ASSETS / f"{name}-{year}.webp"
            image = picture(scenes.loc[scene], f"{name}_{scene}", view)
            image.crop(box).save(target, quality=quality, method=6)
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
        "found": marks(sure(run, "check", now), frames.loc[now], MAP, CROP),
    }


def still(levels: pd.DataFrame) -> Image.Image:
    """The close-up of the example tank in 2026 with its three rings, for the README."""
    tank = levels.set_index(["scene", "osm_id"]).loc[(YEARS["2026"], EXAMPLE)]
    left, top, right, bottom = STILL
    image = Image.open(ASSETS / "tank-2026.webp").convert("RGB")
    middle = image.width / 2, image.height / 2
    scale = STILL_FINER * STILL_WIDTH / (right - left)
    image = image.crop(STILL).resize(
        (STILL_FINER * STILL_WIDTH, round(scale * (bottom - top))), Image.Resampling.LANCZOS
    )
    pen = ImageDraw.Draw(image)
    rings = (
        (0, tank.radius, BONE, 3),
        (tank.wall, tank.radius, BONE, 3),
        (tank.level, tank.radius - ROOF_INSET, ORANGE, 4),
    )
    for height, radius, colour, width in rings:
        x = scale * (middle[0] - left + tank.foot_side / CLOSE_PIXEL)
        lift = tank.foot_up + tank.layover * height
        y = scale * (middle[1] - top - lift / CLOSE_PIXEL)
        pen.circle((x, y), scale * radius / CLOSE_PIXEL, outline=colour, width=STILL_FINER * width)
    return image.resize((STILL_WIDTH, image.height // STILL_FINER), Image.Resampling.LANCZOS)


def version() -> str:
    names = [*LINKED, *(f"assets/{name}" for name in ASSET_NAMES)]
    content = b"".join((PAGE / name).read_bytes() for name in names)
    return hashlib.sha256(content).hexdigest()[:10]


def stamp(html: str, mark: str) -> str:
    return re.sub(r"\?v=\w*", f"?v={mark}", html)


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
        "scene": name,
        "port": scene["port"],
        "unseen": bool(scene["role"] == "test"),
        "size": [LAST_SIZE, LAST_SIZE],
        "bearing": float(view.bearing),
        "found": circles,
        "built": hashlib.sha256((ASSETS / "last.webp").read_bytes()).hexdigest()[:10],
    }
    if last["unseen"]:
        visible = pd.read_csv(DATA / "visible.csv")
        places = pd.read_csv(DATA / "places.csv")

        def inside(rows, cols):
            y, x = around.to_pixel(*view.to_world(rows, cols))
            return (x > 0) & (x < LAST_SIZE) & (y > 0) & (y < LAST_SIZE)

        tanks = visible[visible["scene"] == name]
        last["view"] = view_result(tanks, found, judged_real(name), inside)
        cut = limit(run)
        last["test"] = unseen_result(
            finds(run, "test"), places[places["role"] == "test"], visible, cut
        )
        last["test"] |= {"cut": round(cut, 3), "budget": WRONG_PER_100_KM2}
    (ASSETS / "last.json").write_text(json.dumps(last))


def options(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the page.")
    parser.add_argument("--levels", action="store_true", help="only the tanks and their numbers")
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
    target = ASSETS / "story.json"
    if chosen.levels:
        saved = json.loads(target.read_text())
        story = {key: saved[key] for key in PICTURE_KEYS}
    else:
        if chosen.last:
            last_scene(chosen.run, chosen.last, frames, chosen.test_opened)
        story = harbour(chosen.run, frames) | {"last": chosen.show_last}
    target.write_text(json.dumps(story | level_data(frames)))
    still(pd.read_csv(RESULTS / "levels_from_list.csv")).save(PAGE / "tank.jpg", quality=88)
    index = PAGE / "index.html"
    index.write_text(stamp(index.read_text(), version()))


if __name__ == "__main__":
    main()
