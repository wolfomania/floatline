"""Turn redrawn images and map outlines into training tiles."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tanks.frame import Frame
from tanks.tiles import TILE, area, clip, corners, typical_height

SMALLEST = 8.0
MIN_PICTURE = 0.5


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


def base(found: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = (found[:, 2] - found[:, 0]) / 2
    return found[:, 3] - radius, (found[:, 0] + found[:, 2]) / 2, radius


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
        Image.fromarray(tile.pixels).convert("RGB").save(folder / name)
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
