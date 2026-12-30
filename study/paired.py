"""A bootstrap over ports of the difference between two recipes on the same images."""

import numpy as np
import pandas as pd

from tanks.compare import BUDGETS, INTERVAL, RANGE, by_port, shares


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
