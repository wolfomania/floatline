"""The images that each model trains on and the ones its held-out ports are searched on."""

from pathlib import Path

import pandas as pd

from tanks import dataset
from tanks.ports import MIN_GAP_KM, distance_km

SPLIT = "ICEYE"
UMBRA_PORTS = ("Antwerp", "Hamburg", "Jebel Ali")
EVERY = "all"
DATA = Path(__file__).resolve().parents[1] / "data"


def centre(scene: dict) -> tuple[float, float]:
    lon = (float(scene["west"]) + float(scene["east"])) / 2
    return lon, (float(scene["south"]) + float(scene["north"])) / 2


def apart(scene: dict, others: list[tuple[float, float]]) -> bool:
    return all(distance_km(*centre(scene), *other) >= MIN_GAP_KM for other in others)


def split(
    scenes: list[dict], places: list[dict], groups: pd.DataFrame, group: str
) -> tuple[list[str], list[str]]:
    """The training images with a group of ports held out, and the images of those ports.

    "all" holds out no port. The ports of the groups include the former validation port.
    """
    if group not in {EVERY, *groups["group"]}:
        raise ValueError(f"no group {group} in the written split")
    held = set(groups.loc[groups["group"] == group, "port"])
    listed = set(groups["port"])
    scenes = [
        {**s, "role": "train"} if s["role"] == "tune" and s["port"] in listed else s
        for s in scenes
        if s["satellite"] == SPLIT or s["port"] in UMBRA_PORTS
    ]
    placed = dataset.usable(scenes, places)
    hidden = [
        centre(s)
        for s in scenes
        if s["role"] == "train" and s["satellite"] == SPLIT and s["port"] in held
    ]
    training = [
        s["scene"]
        for s in placed
        if s["role"] == "train" and s["port"] not in held and apart(s, hidden)
    ]
    searched = [
        s["scene"]
        for s in placed
        if s["role"] == "train" and s["satellite"] == SPLIT and s["port"] in held
    ]
    return training, searched


def images(group: str, data: Path = DATA) -> tuple[list[str], list[str]]:
    scenes, places, groups = (
        pd.read_csv(data / f"{name}.csv") for name in ("scenes", "places", "folds")
    )
    return split(scenes.to_dict("records"), places.to_dict("records"), groups, group)
