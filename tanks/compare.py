"""The shares of tanks found by a run, port by port."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tanks import score

BUDGETS = (20, 50, 100)
RANGE = np.arange(20, 101)
INTERVAL = (2.5, 97.5)


@dataclass(frozen=True)
class Port:
    hits: np.ndarray
    wrong: np.ndarray
    area_km2: float


def by_port(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame) -> list[Port]:
    unknown = sorted(set(finds["scene"]) - set(places["scene"]))
    if unknown:
        raise ValueError(f"finds on images outside the pool: {', '.join(unknown)}")
    graded = score.grade(places, visible, finds)
    return [
        Port(
            np.concatenate(images["hits"].tolist()),
            np.concatenate(images["wrong"].tolist()),
            float(images["area_km2"].sum()),
        )
        for _, images in graded.groupby("port")
    ]


def shares(ports: list[Port]) -> np.ndarray:
    hits = np.concatenate([port.hits for port in ports])
    wrong = np.concatenate([port.wrong for port in ports])
    area = sum(port.area_km2 for port in ports)
    if not len(hits):
        return np.full(len(BUDGETS) + 1, np.nan)
    found = score.curve(hits, wrong, area, [*BUDGETS, *RANGE])
    return np.append(found[: len(BUDGETS)], found[len(BUDGETS) :].mean())
