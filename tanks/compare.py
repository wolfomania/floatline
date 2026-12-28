"""Compare the finds of two recipes over the same images, with a bootstrap over ports."""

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


def compare(
    places: pd.DataFrame,
    visible: pd.DataFrame,
    first: pd.DataFrame | list[pd.DataFrame],
    second: pd.DataFrame | list[pd.DataFrame],
    draws: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    firsts = first if isinstance(first, list) else [first]
    olds = [by_port(places, visible, finds) for finds in firsts]
    seconds = second if isinstance(second, list) else [second]
    news = [by_port(places, visible, finds) for finds in seconds]
    count = len(news[0])
    if count < 2:
        raise ValueError("a bootstrap over ports needs at least two ports")

    def both(pick) -> tuple[np.ndarray, ...]:
        return tuple(
            np.mean([shares([ports[i] for i in pick]) for ports in side], axis=0)
            for side in (olds, news)
        )

    before, after = both(range(count))
    picks = np.random.default_rng(seed).integers(count, size=(draws, count))
    gains = np.array([np.subtract(*both(pick)[::-1]) for pick in picks])
    low, high = np.nanpercentile(gains, INTERVAL, axis=0)
    return pd.DataFrame(
        {"first": before, "second": after, "difference": after - before, "low": low, "high": high},
        index=[*map(str, BUDGETS), f"{RANGE[0]}-{RANGE[-1]}"],
    )
