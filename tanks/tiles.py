"""Cut a redrawn image into square tiles, and put the answers back together."""

from collections.abc import Callable

import numpy as np

TILE = 576
STEP = 384
KNOWN_DIAMETERS = (5, 10, 20, 30)
TYPICAL_HEIGHTS = (7, 9.5, 13, 15)


def typical_height(diameter: np.ndarray, height: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(height), np.interp(diameter, KNOWN_DIAMETERS, TYPICAL_HEIGHTS), height)


def corners(size: int, tile: int = TILE, step: int = STEP) -> list[int]:
    if size <= tile:
        return [0]
    count = int(np.ceil((size - tile) / step)) + 1
    return np.linspace(0, size - tile, count).round().astype(int).tolist()


def area(boxes: np.ndarray) -> np.ndarray:
    return np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)


def clip(boxes: np.ndarray, tile: int = TILE, share: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    inside = np.clip(boxes, 0, tile)
    kept = area(inside) >= share * area(boxes)
    return inside[kept], kept


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    low = np.maximum(box[:2], others[:, :2])
    high = np.minimum(box[2:], others[:, 2:])
    shared = np.prod(np.maximum(high - low, 0), axis=1)
    return shared / (area(box[None]) + area(others) - shared)


def keep_in_order(
    centres: np.ndarray, cell: float, scores: np.ndarray, clashes: Callable
) -> np.ndarray:
    """Keep boxes by falling score, comparing each only with those kept in the cells around it."""
    keys = [tuple(key) for key in np.floor(centres / max(cell, 1.0)).astype(int).tolist()]
    grid, kept = {}, []
    for index in np.argsort(-scores, kind="stable").tolist():
        across, down = keys[index]
        near = [
            other
            for side in (-1, 0, 1)
            for up in (-1, 0, 1)
            for other in grid.get((across + side, down + up), ())
        ]
        if not near or not clashes(index, near).any():
            kept.append(index)
            grid.setdefault((across, down), []).append(index)
    return np.array(kept, int)


def merge(boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.5) -> np.ndarray:
    def clashes(index: int, near: list[int]) -> np.ndarray:
        return ~(iou(boxes[index], boxes[near]) < overlap)

    cell = float((boxes[:, 2:] - boxes[:, :2]).max(initial=0))
    kept = keep_in_order((boxes[:, :2] + boxes[:, 2:]) / 2, cell, scores, clashes)
    flat = np.flatnonzero(area(boxes) == 0)
    if len(flat):
        kept = kept[~np.isin(kept, np.delete(flat, np.argmax(scores[flat])))]
    return kept
