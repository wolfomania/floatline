"""Split the ICEYE training ports into two halves that take turns being held out."""

from itertools import product

import numpy as np
import pandas as pd

from tanks import finder

SPLIT = "ICEYE"
BALANCED = ["tanks", "ports", "area_km2"]


def ports(scenes: list[dict], visible: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    chosen = pd.DataFrame(
        [s for s in scenes if s["role"] == "train" and s["satellite"] == SPLIT],
        columns=["scene", "port"],
    )
    area = places.set_index("scene")["area_km2"]
    missing = sorted(set(chosen["scene"]) - set(area.index))
    if missing:
        raise ValueError(f"no area for {', '.join(missing)}")
    counted = visible[visible["counts"].astype(bool)]["scene"].value_counts()
    chosen = chosen.assign(
        tanks=chosen["scene"].map(counted).fillna(0).astype(int),
        area_km2=chosen["scene"].map(area),
    )
    return chosen.groupby("port", as_index=False).agg(
        images=("scene", "size"), tanks=("tanks", "sum"), area_km2=("area_km2", "sum")
    )


def imbalance(shares: np.ndarray, side: np.ndarray) -> float:
    return float(((shares[side].sum(axis=0) - 0.5) ** 2).sum())


def halve(shares: np.ndarray) -> np.ndarray:
    side = np.arange(len(shares)) % 2 == 1
    while True:
        changes = []
        for first, second in product(range(len(shares)), repeat=2):
            if first <= second:
                changed = side.copy()
                changed[list({first, second})] ^= True
                changes.append(changed)
        best = min(changes, key=lambda changed: imbalance(shares, changed))
        if imbalance(shares, best) >= imbalance(shares, side) - 1e-12:
            return side
        side = best


def table(scenes: list[dict], visible: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    found = ports(scenes, visible, places)
    largest = found.sort_values(
        ["tanks", "area_km2", "port"], ascending=[False, False, True]
    ).assign(ports=1)
    totals = largest[BALANCED].sum().replace(0, 1)
    side = halve((largest[BALANCED] / totals).to_numpy(float))
    if side[0]:
        side = ~side
    fold = pd.Series(side.astype(int), index=largest.index)
    return found.assign(fold=fold)


def fold(
    scenes: list[dict],
    visible: pd.DataFrame,
    places: pd.DataFrame,
    index: int,
    satellites: list[str] | tuple[str, ...] = ("ICEYE", "Umbra"),
) -> tuple[dict[str, list[str]], list[str]]:
    if index not in (0, 1):
        raise ValueError(f"fold must be 0 or 1, not {index}")
    halves = table(scenes, visible, places)
    held = halves.loc[halves["fold"] == index, "port"].tolist()
    kept = [s for s in scenes if not (s["role"] == "train" and s["port"] in held)]
    return finder.choose(kept, list(satellites)), held
