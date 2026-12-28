"""Compare found tanks with the map: hits, misses and wrong boxes."""

import numpy as np
import pandas as pd


def match(tanks: pd.DataFrame, finds: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    places = tanks[["row", "col"]].to_numpy(float)
    reach = tanks["radius"].to_numpy(float)
    taken = np.full(len(tanks), np.nan)
    wrong = []
    for find in finds.sort_values("score", ascending=False, kind="stable").itertuples():
        gap = np.hypot(*(places - [find.row, find.col]).T) / reach
        free = np.where(np.isnan(taken), gap, np.inf)
        nearest = int(np.argmin(free)) if len(free) else -1
        if nearest >= 0 and free[nearest] <= 1:
            taken[nearest] = find.score
        else:
            wrong.append(find.score)
    return taken[tanks["counts"].to_numpy(bool)], np.array(wrong)


def cut_offs(wrong: np.ndarray, area_km2: float, budgets) -> np.ndarray:
    allowed = np.floor(np.asarray(budgets) * area_km2 / 100).astype(int)
    ordered = np.append(np.sort(wrong)[::-1], -np.inf)
    return ordered[np.minimum(allowed, len(wrong))]


def cut_off(wrong: np.ndarray, area_km2: float, budget: float) -> float:
    return float(cut_offs(wrong, area_km2, budget))


def curve(hits: np.ndarray, wrong: np.ndarray, area_km2: float, budgets) -> np.ndarray:
    ordered = np.sort(np.nan_to_num(hits, nan=-np.inf))
    above = len(ordered) - np.searchsorted(ordered, cut_offs(wrong, area_km2, budgets), "right")
    return above / len(ordered)


def found_at(hits: np.ndarray, wrong: np.ndarray, area_km2: float, budget: float) -> float:
    return float(curve(hits, wrong, area_km2, budget))


def grade(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for place in places.itertuples():
        tanks = visible[visible["scene"] == place.scene]
        found = finds[finds["scene"] == place.scene]
        hits, wrong = match(tanks, found)
        rows.append({"scene": place.scene, "port": place.port, "hits": hits, "wrong": wrong})
    return pd.DataFrame(rows).assign(area_km2=places["area_km2"].to_numpy())


def recall(graded: pd.DataFrame, budget: float) -> float:
    hits, wrong = (np.concatenate(graded[name].tolist()) for name in ("hits", "wrong"))
    return found_at(hits, wrong, graded["area_km2"].sum(), budget)


def threshold(graded: pd.DataFrame, budget: float) -> float:
    return cut_off(np.concatenate(graded["wrong"].tolist()), graded["area_km2"].sum(), budget)


def at_threshold(graded: pd.DataFrame, limit: float) -> pd.DataFrame:
    return graded[["scene", "port", "area_km2"]].assign(
        tanks=graded["hits"].map(len),
        found=graded["hits"].map(lambda scores: int((scores > limit).sum())),
        wrong=graded["wrong"].map(lambda scores: int((scores > limit).sum())),
    )
