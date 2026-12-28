"""Compare readings with the laser and with each other."""

import pandas as pd

MINUTES_APART = pd.Timedelta(minutes=10)
STILL = 1.0


def taken_at(scene: pd.Series) -> pd.Series:
    return pd.to_datetime(scene.str[-19:], format="%Y-%m-%d-%H-%M-%S")


def minutes_apart(levels: pd.DataFrame) -> pd.DataFrame:
    clear = levels[levels["shows_roof"]].assign(time=lambda table: taken_at(table["scene"]))
    pairs = clear.merge(clear, on="osm_id", suffixes=("", "_later"))
    gap = pairs["time_later"] - pairs["time"]
    chosen = pairs[(gap > pd.Timedelta(0)) & (gap < MINUTES_APART)]
    return chosen[["osm_id", "time", "roof", "roof_later"]].reset_index(drop=True)


def within(first: pd.Series, second: pd.Series, metres: float) -> float:
    return float(((first - second).abs() < metres).mean())


def stable(levels: pd.DataFrame, since: str = "2025-10-15", images: int = 5) -> pd.DataFrame:
    clear = levels[levels["shows_roof"] & (taken_at(levels["scene"]) >= since)]
    roofs = clear.groupby("osm_id")["roof"].agg(["size", "median", "min", "max"])
    still = (roofs["size"] >= images) & (roofs["max"] - roofs["min"] <= STILL)
    return roofs[still][["size", "median"]].set_axis(["images", "radar"], axis=1)
