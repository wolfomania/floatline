"""Compare found tanks with the map: hits, misses and wrong boxes."""

import numpy as np
import pandas as pd

LARGE = 20.0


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


def found_at(hits: np.ndarray, wrong: np.ndarray, area_km2: float, budget: float) -> float:
    allowed = int(np.floor(budget * area_km2 / 100))
    ordered = np.sort(wrong)[::-1]
    threshold = ordered[allowed] if allowed < len(ordered) else -np.inf
    return float(np.mean(np.nan_to_num(hits, nan=-np.inf) > threshold))
