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
from tanks.tiles import TILE, area, clip, corners, typical_height

SMALLEST = 8.0
COUNTED = 20.0
MIN_PICTURE = 0.5
GUIDE_DIAMETER = 15.0
MIN_GUIDES = 5
MAX_GUIDES = 80
REACH = 140.0
FAR_UP = np.arange(-90.0, 90.1, 1.0)
FAR_SIDE = np.arange(-45.0, 45.1, 1.0)
FAR_GAIN = 1.3
FAR_STRENGTH = 0.25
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


def guides(image: np.ndarray, frame: Frame, tanks: pd.DataFrame) -> tuple[list, list]:
    reach = round(REACH / frame.pixel)
    rows, cols = frame.to_pixel(tanks["lon"], tanks["lat"])
    inside = (np.minimum(rows, cols) > reach) & (np.maximum(rows, cols) < frame.size - reach)
    wide = tanks["diameter"].to_numpy() >= GUIDE_DIAMETER
    chosen = tanks[inside & wide].nlargest(MAX_GUIDES, "diameter")
    rows, cols = frame.to_pixel(chosen["lon"], chosen["lat"])
    pictures, radii = [], []
    for row, col, diameter in zip(rows, cols, chosen["diameter"], strict=True):
        top, left = round(row) - reach, round(col) - reach
        cutout = image[top : top + 2 * reach + 1, left : left + 2 * reach + 1]
        if (cutout > 0).mean() > MIN_PICTURE:
            level = 2.0 ** (cutout.astype("float32") / BYTES_PER_DOUBLING)
            pictures.append(rings.contrast(level, frame.pixel))
            radii.append(diameter / 2)
    return pictures, radii


def locate(image: np.ndarray, frame: Frame, tanks: pd.DataFrame) -> rings.Placement:
    pictures, radii = guides(image, frame, tanks)
    if len(pictures) < MIN_GUIDES:
        return rings.Placement(0.0, 0.0, 0.0)
    near = rings.align(pictures, radii, frame.pixel)
    far = rings.align(pictures, radii, frame.pixel, FAR_UP, FAR_SIDE)
    return far if far.strength > max(FAR_GAIN * near.strength, FAR_STRENGTH) else near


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
            "counts": (
                (tanks["diameter"] >= COUNTED) & ~tanks["is_water"] & tanks["mapped"]
            ).to_numpy(),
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
    kept = []
    for index in np.argsort(-scores, kind="stable"):
        gap = np.hypot(row[kept] - row[index], col[kept] - col[index])
        if (gap >= CLOSEST * (radius[kept] + radius[index])).all():
            kept.append(index)
    return np.array(kept, int)


def cut(
    image: np.ndarray, labels: np.ndarray, empty_share: float, seed: int, everything: bool = False
) -> list[Tile]:
    full, empty = [], []
    for row in corners(image.shape[0]):
        for col in corners(image.shape[1]):
            pixels = image[row : row + TILE, col : col + TILE]
            if (pixels > 0).mean() < MIN_PICTURE:
                continue
            inside, _ = clip(labels - [col, row, col, row])
            tile = Tile(row, col, pixels, inside[area(inside) > 0])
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
