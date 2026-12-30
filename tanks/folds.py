"""Split the ICEYE training ports into halves or groups that take turns being held out."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from tanks import dataset, finder
from tanks.ports import MIN_GAP_KM, distance_km

SPLIT = "ICEYE"
BALANCED = ["tanks", "ports", "area_km2"]
FROZEN = ["port", "fold", "tanks"]
EVERY = "all"


def ports(scenes: list[dict], visible: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    placed = dataset.usable(scenes, places.to_dict("records"))
    chosen = pd.DataFrame(
        [s for s in placed if s["role"] == "train" and s["satellite"] == SPLIT],
        columns=["scene", "port"],
    )
    area = places.set_index("scene")["area_km2"]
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


def freeze(scenes: list[dict], visible: pd.DataFrame, places: pd.DataFrame, path: Path) -> None:
    if path.exists() and "group" in pd.read_csv(path):
        raise ValueError(f"{path} holds the groups; it is not written again")
    table(scenes, visible, places)[FROZEN].to_csv(path, index=False)


def centre(scene: dict) -> tuple[float, float]:
    lon = (float(scene["west"]) + float(scene["east"])) / 2
    return lon, (float(scene["south"]) + float(scene["north"])) / 2


def apart(scene: dict, others: list[tuple[float, float]]) -> bool:
    return all(distance_km(*centre(scene), *other) >= MIN_GAP_KM for other in others)


def fold(
    scenes: list[dict],
    visible: pd.DataFrame,
    places: pd.DataFrame,
    index: int | str,
    satellites: list[str] | tuple[str, ...] = ("ICEYE", "Umbra"),
    frozen: pd.DataFrame | None = None,
) -> tuple[dict[str, list[str]], list[str]]:
    """A number holds out a half, a letter a group of the written split and "all" no port.

    The groups and "all" also train on the ports that are otherwise used for validation.
    """
    if isinstance(index, str):
        if frozen is None or index not in {EVERY, *frozen["group"]}:
            raise ValueError(f"no group {index} in the written split")
        held = frozen.loc[frozen["group"] == index, "port"].tolist()
        listed = set(frozen["port"])
        scenes = [
            {**s, "role": "train"} if s["role"] == "tune" and s["port"] in listed else s
            for s in scenes
        ]
    else:
        if index not in (0, 1):
            raise ValueError(f"fold must be 0 or 1, not {index}")
        halves = table(scenes, visible, places)
        if frozen is not None:
            missing = sorted(set(halves["port"]) - set(frozen["port"]))
            if missing:
                raise ValueError(f"no fold for {', '.join(missing)}")
            halves = frozen
        held = halves.loc[halves["fold"] == index, "port"].tolist()
    placed = dataset.usable(scenes, places.to_dict("records"))
    hidden = [
        centre(s)
        for s in scenes
        if s["role"] == "train" and s["satellite"] == SPLIT and s["port"] in held
    ]
    kept = [
        s for s in placed if s["role"] != "train" or (s["port"] not in held and apart(s, hidden))
    ]
    return finder.choose(kept, list(satellites)), held
