"""Turn redrawn images and map outlines into training tiles."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tanks import rings
from tanks.frame import Frame
from tanks.render import BYTES_PER_DOUBLING
from tanks.tiles import TILE, area, clip, corners, keep_in_order, typical_height

SMALLEST = 8.0
LEARNED = 12.0
FILLED = 0.5
COUNTED = 20.0
MIN_PICTURE = 0.5
GUIDE_DIAMETER = 10.0
GUIDE_PICTURE = 0.9
MIN_GUIDES = 5
MAX_GUIDES = 80
MARGIN = 10.0
REACH = 140.0
SEARCH_UP = np.arange(-60.0, 80.1, 1.0)
SEARCH_SIDE = np.arange(-30.0, 30.1, 1.0)
SURE = 0.45
CLOSEST = 0.7


@dataclass(frozen=True)
class Tile:
    row: int
    col: int
    pixels: np.ndarray
    boxes: np.ndarray


def boxes(frame: Frame, tanks: pd.DataFrame) -> np.ndarray:
    height = typical_height(tanks["diameter"].to_numpy(), tanks["height"].to_numpy())
    sides = frame.box(tanks["lon"], tanks["lat"], tanks["diameter"].to_numpy(), height)
    return np.column_stack(sides)


def window(image: np.ndarray, row: int, col: int, reach: int) -> np.ndarray:
    cutout = np.zeros((2 * reach + 1, 2 * reach + 1), image.dtype)
    part = image[max(row - reach, 0) : row + reach + 1, max(col - reach, 0) : col + reach + 1]
    top, left = max(reach - row, 0), max(reach - col, 0)
    cutout[top : top + part.shape[0], left : left + part.shape[1]] = part
    return cutout


def guides(image: np.ndarray, frame: Frame, tanks: pd.DataFrame) -> list[tuple]:
    reach = round(REACH / frame.pixel)
    rows, cols = frame.to_pixel(tanks["lon"], tanks["lat"])
    inside = (np.minimum(rows, cols) >= 0) & (np.maximum(rows, cols) <= frame.size - 1)
    wide = tanks["diameter"].to_numpy() >= GUIDE_DIAMETER
    order = np.argsort(-tanks["diameter"].to_numpy(), kind="stable")
    found = []
    for index in order[(inside & wide)[order]]:
        cutout = window(image, round(rows[index]), round(cols[index]), reach)
        radius = tanks["diameter"].iat[index] / 2
        near = round((radius + MARGIN) / frame.pixel)
        around = cutout[reach - near : reach + near + 1, reach - near : reach + near + 1]
        if (around > 0).mean() >= GUIDE_PICTURE:
            found.append((cutout, radius))
        if len(found) == MAX_GUIDES:
            break
    return found


def surfaces(cutout: np.ndarray, radius: float, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    level = 2.0 ** (cutout.astype("float32") / BYTES_PER_DOUBLING)
    picture = rings.hide(rings.contrast(level, pixel), cutout > 0, pixel)
    front = rings.arc(picture, radius, SEARCH_UP, SEARCH_SIDE, 1, pixel)
    half = cutout[::2, ::2].astype(float)
    dark = rings.darkness(half, half > 0, radius, SEARCH_UP, SEARCH_SIDE, 2 * pixel)
    return front.astype("float32"), dark.astype("float32")


def locate(image: np.ndarray, frame: Frame, tanks: pd.DataFrame) -> rings.Placement:
    found = guides(image, frame, tanks)
    if len(found) < MIN_GUIDES:
        return rings.Placement(0.0, 0.0, 0.0)
    radii = np.array([radius for _, radius in found])
    scored = [surfaces(cutout, radius, frame.pixel) for cutout, radius in found]
    fronts, darks = (np.array(kind) for kind in zip(*scored, strict=True))
    return rings.match(fronts, darks, radii, SEARCH_UP, SEARCH_SIDE)


def aligned(shift: rings.Placement) -> bool:
    return shift.strength >= SURE


def usable(scenes: list[dict], places: list[dict]) -> list[dict]:
    placed = {place["scene"] for place in places}
    return [scene for scene in scenes if scene["scene"] in placed]


def rejected(errors: list[dict], scene: str) -> set[str]:
    return {error["osm_id"] for error in errors if error["scene"] == scene}


def strike(rows: list[dict], errors: list[dict]) -> list[dict]:
    gone = {(error["scene"], error["osm_id"]) for error in errors}
    return [
        {**row, "counts": False} if (row["scene"], row["osm_id"]) in gone else row for row in rows
    ]


def replaced(rows: list[dict], new: list[dict]) -> list[dict]:
    """The rows with those of the images in new swapped out, images in order of name."""
    scenes = {row["scene"] for row in new}
    kept = [row for row in rows if row["scene"] not in scenes]
    return sorted(kept + new, key=lambda row: row["scene"])


def countable(tanks: pd.DataFrame) -> pd.Series:
    return (tanks["diameter"] >= COUNTED) & ~tanks["is_water"]


def with_rejected(
    visible: pd.DataFrame, mapped: pd.DataFrame, errors: pd.DataFrame
) -> pd.DataFrame:
    keys = ["scene", "osm_id"]
    listed = pd.MultiIndex.from_frame(visible[keys]).isin(pd.MultiIndex.from_frame(errors[keys]))
    would = visible["osm_id"].isin(mapped.loc[countable(mapped), "osm_id"])
    return visible.assign(counts=visible["counts"] | (listed & would))


def visible(
    image: np.ndarray, frame: Frame, tanks: pd.DataFrame, shift: rings.Placement
) -> pd.DataFrame:
    rows, cols = frame.to_pixel(tanks["lon"], tanks["lat"])
    table = pd.DataFrame(
        {
            "osm_id": tanks["osm_id"].to_numpy(),
            "row": np.round(rows - shift.up / frame.pixel, 1),
            "col": np.round(cols + shift.side / frame.pixel, 1),
            "radius": np.round(tanks["diameter"].to_numpy() / 2 / frame.pixel, 1),
            "counts": (countable(tanks) & tanks["mapped"]).to_numpy(),
        }
    )
    inside = table[["row", "col"]].ge(0).all(axis=1) & table[["row", "col"]].lt(frame.size).all(
        axis=1
    )
    table = table[inside]
    return table[image[table["row"].astype(int), table["col"].astype(int)] > 0]


def move(boxes: np.ndarray, shift: rings.Placement, pixel: float) -> np.ndarray:
    up, side = shift.up / pixel, shift.side / pixel
    return boxes + [side, -up, side, -up]


def base(found: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = (found[:, 2] - found[:, 0]) / 2
    return found[:, 3] - radius, (found[:, 0] + found[:, 2]) / 2, radius


def read_finds(path: str | Path) -> pd.DataFrame:
    finds = pd.read_csv(path)
    row, col, radius = base(finds[["left", "top", "right", "bottom"]].to_numpy(float))
    return finds.assign(row=row, col=col, radius=radius)


def outline(frame: Frame, shift: rings.Placement, found: np.ndarray) -> pd.DataFrame:
    row, col, radius = base(found)
    lon, lat = frame.to_world(row + shift.up / frame.pixel, col - shift.side / frame.pixel)
    lift = found[:, 3] - found[:, 1] - 2 * radius
    return pd.DataFrame(
        {
            "lon": lon,
            "lat": lat,
            "diameter": 2 * radius * frame.pixel,
            "height": lift * frame.pixel / frame.layover,
        }
    )


def stand_apart(found: np.ndarray, scores: np.ndarray) -> np.ndarray:
    row, col, radius = base(found)

    def clashes(index: int, near: list[int]) -> np.ndarray:
        gap = np.hypot(row[near] - row[index], col[near] - col[index])
        return ~(gap >= CLOSEST * (radius[near] + radius[index]))

    cell = float(2 * CLOSEST * radius.max(initial=0))
    return keep_in_order(np.column_stack([col, row]), cell, scores, clashes)


def filled(pixels: np.ndarray, boxes: np.ndarray, share: float = FILLED) -> np.ndarray:
    """Which boxes of a tile hold picture in at least the share of their pixels."""
    low = np.floor(boxes[:, :2]).astype(int)
    high = np.ceil(boxes[:, 2:]).astype(int)
    return np.array(
        [
            (pixels[top:bottom, left:right] > 0).mean() >= share
            for (left, top), (right, bottom) in zip(low, high, strict=True)
        ],
        bool,
    )


def cut(
    image: np.ndarray,
    labels: np.ndarray,
    empty_share: float,
    seed: int,
    everything: bool = False,
    share: float = 0.0,
) -> list[Tile]:
    full, empty = [], []
    for row in corners(image.shape[0]):
        for col in corners(image.shape[1]):
            pixels = image[row : row + TILE, col : col + TILE]
            if (pixels > 0).mean() < MIN_PICTURE:
                continue
            inside, _ = clip(labels - [col, row, col, row])
            inside = inside[area(inside) > 0]
            if share:
                inside = inside[filled(pixels, inside, share)]
            tile = Tile(row, col, pixels, inside)
            (full if len(tile.boxes) else empty).append(tile)
    if everything:
        return full + empty
    wanted = min(round(empty_share * len(full)), len(empty))
    picks = np.random.default_rng(seed).choice(len(empty), wanted, replace=False)
    return full + [empty[index] for index in picks]


def save(tiles: list[tuple[str, Tile]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for scene, tile in tiles:
        name = f"{scene}_{tile.row}_{tile.col}.png"
        Image.fromarray(tile.pixels).convert("RGB").save(folder / name, compress_level=1)
        images.append({"id": len(images), "file_name": name, "width": TILE, "height": TILE})
        for left, top, right, bottom in tile.boxes.tolist():
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": images[-1]["id"],
                    "category_id": 1,
                    "bbox": [left, top, right - left, bottom - top],
                    "area": (right - left) * (bottom - top),
                    "iscrowd": 0,
                }
            )
    content = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "tank", "supercategory": "none"}],
    }
    (folder / "_annotations.coco.json").write_text(json.dumps(content))
