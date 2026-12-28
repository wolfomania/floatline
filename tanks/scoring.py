"""Grade the saved finds of one run on the benchmarks."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from tanks import compare, dataset, score
from tanks.render import PIXEL

ROOT = Path(__file__).resolve().parents[1]
LABEL_COMMIT = "acef542"
LABEL_VERSION = 2
BUDGETS = compare.BUDGETS
SIZE_BUDGET = 100
FIXED_SCORE = 0.5
MIN_SCORE = 0.1
SIZES = {"20-30 m": (20, 30), "30-50 m": (30, 50), "over 50 m": (50, np.inf)}
PORTS = {"tianjin": "tune", "rotterdam": "check"}
BOXES = ["left", "top", "right", "bottom"]
CURVE_BUDGETS = [int(b) for b in np.unique(np.round(np.geomspace(5, 200, 25)))]


def apart(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    row, col, radius = dataset.base(boxes)
    tree = cKDTree(np.column_stack([row, col]))
    alive = np.zeros(len(row), bool)
    reach = dataset.CLOSEST * 2 * radius.max(initial=0)
    for index in np.argsort(-scores, kind="stable"):
        near = [n for n in tree.query_ball_point([row[index], col[index]], reach) if alive[n]]
        gap = np.hypot(row[near] - row[index], col[near] - col[index])
        alive[index] = (gap >= dataset.CLOSEST * (radius[near] + radius[index])).all()
    return np.flatnonzero(alive)


def load_finds(path: Path, floor: float = MIN_SCORE) -> pd.DataFrame:
    finds = pd.read_csv(path)
    finds = finds[finds["score"] >= floor]
    if not set(BOXES) <= set(finds):
        return finds
    kept = [
        image.iloc[apart(image[BOXES].to_numpy(float), image["score"].to_numpy(float))]
        for _, image in finds.groupby("scene")
    ]
    finds = pd.concat(kept, ignore_index=True)
    row, col, radius = dataset.base(finds[BOXES].to_numpy(float))
    return finds.assign(row=row, col=col, radius=radius)


def pairs(tanks: pd.DataFrame, finds: pd.DataFrame) -> np.ndarray:
    places = tanks[["row", "col"]].to_numpy(float)
    reach = tanks["radius"].to_numpy(float)
    taken = np.full(len(tanks), -1)
    if not len(tanks):
        return taken
    spots = finds[["row", "col"]].to_numpy(float)
    order = np.argsort(-finds["score"].to_numpy(float), kind="stable")
    for index in order[score.within(places, reach, spots)[order]]:
        gap = np.hypot(*(places - spots[index]).T) / reach
        free = np.where(taken < 0, gap, np.inf)
        nearest = int(np.argmin(free))
        if free[nearest] <= 1:
            taken[nearest] = index
    return taken


def average_precision(hits: np.ndarray, wrong: np.ndarray) -> float:
    seen = hits[~np.isnan(hits)]
    scores = np.concatenate([seen, wrong])
    right = np.concatenate([np.ones(len(seen)), np.zeros(len(wrong))])
    right = right[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    return float((best_after * right).sum() / len(hits))


def at_score(hits: np.ndarray, wrong: np.ndarray, limit: float) -> tuple[float | None, float]:
    found = int((hits >= limit).sum())
    boxes = found + int((wrong >= limit).sum())
    return (found / boxes if boxes else None), found / len(hits)


def percent(share: float | None) -> float | None:
    return None if share is None else round(100 * float(share), 1)


def by_size(diameters: np.ndarray, seen: np.ndarray) -> dict:
    groups = {}
    for name, (low, high) in SIZES.items():
        inside = (diameters >= low) & (diameters < high)
        share = percent(seen[inside].mean()) if inside.any() else None
        groups[name] = {"tanks": int(inside.sum()), "found": share}
    return groups


def pool(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame) -> compare.Port:
    graded = score.grade(places, visible, finds)
    hits, wrong = (np.concatenate(graded[name].tolist()) for name in ("hits", "wrong"))
    return compare.Port(hits, wrong, float(graded["area_km2"].sum()))


def precision_curve(hits: np.ndarray, wrong: np.ndarray) -> list[float | None]:
    seen = hits[~np.isnan(hits)]
    scores = np.concatenate([seen, wrong])
    right = np.concatenate([np.ones(len(seen)), np.zeros(len(wrong))])
    right = right[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    recall = 100 * np.cumsum(right) / len(hits)
    places = np.searchsorted(recall, np.arange(1, 101))
    return [percent(best_after[i]) if i < len(right) else None for i in places]


def curves(port: compare.Port) -> dict:
    shares = score.curve(port.hits, port.wrong, port.area_km2, CURVE_BUDGETS)
    return {
        "found_curve": [percent(share) for share in shares],
        "precision_curve": precision_curve(port.hits, port.wrong),
    }


def port_scores(port: compare.Port, scored: bool) -> dict:
    values = compare.shares([port])
    result = {"tanks": len(port.hits), "area_km2": round(port.area_km2, 2)}
    result |= {f"found_{budget}": percent(values[i]) for i, budget in enumerate(BUDGETS)}
    result["found_20_100"] = percent(values[-1])
    result["average_precision"] = percent(average_precision(port.hits, port.wrong))
    precision, recall = at_score(port.hits, port.wrong, FIXED_SCORE)
    result["precision_at_score"] = percent(precision) if scored else None
    result["recall_at_score"] = percent(recall) if scored else None
    return result


def matched(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame, limit: float):
    rows = []
    for scene in places["scene"]:
        tanks = visible[visible["scene"] == scene]
        found = finds[finds["scene"] == scene].reset_index(drop=True)
        for tank, index in zip(tanks.itertuples(), pairs(tanks, found), strict=True):
            if not tank.counts:
                continue
            row = {"diameter": 2 * tank.radius * PIXEL, "seen": False}
            if index >= 0 and found["score"][index] > limit:
                find = found.iloc[index]
                row["seen"] = True
                row["centre"] = np.hypot(find.row - tank.row, find.col - tank.col) * PIXEL
                row["width"] = abs(find.radius - tank.radius) * 2 * PIXEL
            rows.append(row)
    return pd.DataFrame(rows, columns=["diameter", "seen", "centre", "width"])


def development_scores(places, visible, finds: dict, scored: bool) -> dict:
    chosen = {port: places[places["role"] == role] for port, role in PORTS.items()}
    ports = {port: pool(chosen[port], visible, finds[port]) for port in PORTS}
    wrong = np.concatenate([port.wrong for port in ports.values()])
    limit = score.cut_off(wrong, sum(port.area_km2 for port in ports.values()), SIZE_BUDGET)
    tanks = pd.concat([matched(chosen[port], visible, finds[port], limit) for port in PORTS])
    seen = tanks["seen"].to_numpy(bool)
    return {
        "label_commit": LABEL_COMMIT,
        "ports": {
            port: {
                "images": len(chosen[port]),
                **port_scores(ports[port], scored),
                **curves(ports[port]),
            }
            for port in PORTS
        },
        "by_diameter": by_size(tanks["diameter"].to_numpy(), seen),
        "box_position": {
            "matched_tanks": int(seen.sum()),
            "median_centre_distance_m": round(float(tanks["centre"].median()), 2),
            "median_diameter_error_m": round(float(tanks["width"].median()), 2),
        },
    }


def training_scores(
    places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame, misplaced: list[str]
) -> dict:
    chosen = places[places["scene"].isin(finds["scene"])]
    wrong_labels = chosen["scene"].isin(misplaced)
    iceye = chosen["scene"].str.startswith("ICEYE")
    groups = {
        "ICEYE": chosen[iceye & ~wrong_labels],
        "ICEYE, misplaced labels": chosen[iceye & wrong_labels],
        "Umbra": chosen[~iceye],
    }
    result = {}
    for name, images in groups.items():
        if len(images):
            port = pool(images, visible, finds[finds["scene"].isin(images["scene"])])
            result[name] = {"images": len(images), **port_scores(port, scored=True)}
    return result
