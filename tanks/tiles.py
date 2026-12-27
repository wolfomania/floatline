"""Cut a redrawn image into square tiles, and put the answers back together."""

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


def merge(boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.5) -> np.ndarray:
    waiting = np.argsort(-scores, kind="stable")
    kept = []
    while waiting.size:
        best, rest = waiting[0], waiting[1:]
        kept.append(best)
        waiting = rest[iou(boxes[best], boxes[rest]) < overlap]
    return np.array(kept, int)
