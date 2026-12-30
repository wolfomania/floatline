"""Print how the old and the new level reader compare with aerial photos.

Reads results/level_check.csv: one row per tank and radar image. The development rows are Umbra
images of Botlek, the test rows one ICEYE image of Europoort taken 2.4 days after the photo.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TABLE = Path(__file__).resolve().parent.parent / "results" / "level_check.csv"
DRAWS = 4000
MOVED = 1.0
NEARLY_FULL = 2.5
READERS = ("old", "new")


def numbers(rows: pd.DataFrame, reader: str) -> np.ndarray:
    given = rows[rows[f"given_{reader}"]]
    error = (given[f"level_{reader}"] - given["level_photo"]).to_numpy()
    if not len(error):
        return np.r_[0.0, np.full(5, np.nan)]
    size = np.abs(error)
    shares = [100 * np.mean(size < 1), 100 * np.mean(size < 2), 100 * np.mean(size > 3)]
    return np.array([len(error), np.median(error), np.median(size), *shares])


def intervals(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Values per reader and their bootstrap draws over tanks."""
    codes, tanks = pd.factorize(rows["osm_id"])
    members = [np.flatnonzero(codes == number) for number in range(len(tanks))]
    random = np.random.default_rng(0)
    draws = []
    for _ in range(DRAWS):
        chosen = random.integers(0, len(members), len(members))
        sample = rows.iloc[np.concatenate([members[number] for number in chosen])]
        draws.append([numbers(sample, reader) for reader in READERS])
    return np.array([numbers(rows, reader) for reader in READERS]), np.array(draws)


def show(rows: pd.DataFrame, title: str):
    values, draws = intervals(rows)
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    print(f"== {title}: {len(rows)} readings, {rows['osm_id'].nunique()} tanks")
    for k, reader in enumerate(READERS):
        parts = [
            f"{name} {values[k][j]:.{d}f} ({low[k][j]:.{d}f} to {high[k][j]:.{d}f})"
            for j, name, d in (
                (1, "median error", 2),
                (2, "median absolute", 2),
                (3, "% within 1 m", 0),
                (4, "% within 2 m", 0),
                (5, "% over 3 m", 0),
            )
        ]
        print(f"  {reader}: {values[k][0]:.0f} levels | " + " | ".join(parts))
    change = np.nanpercentile(draws[:, 1] - draws[:, 0], [2.5, 97.5], axis=0)
    print(
        f"  new minus old: median absolute {values[1][2] - values[0][2]:+.2f}"
        f" ({change[0][2]:+.2f} to {change[1][2]:+.2f}) | points within 1 m"
        f" {values[1][3] - values[0][3]:+.0f} ({change[0][3]:+.0f} to {change[1][3]:+.0f})"
    )
    for reader in READERS:
        given = rows[rows[f"given_{reader}"]]
        rank = spearmanr(given[f"level_{reader}"], given["level_photo"]).statistic
        print(f"  {reader}: rank correlation with the photo {rank:.2f}")


def within(level, rows: pd.DataFrame) -> str:
    error = (level - rows["level_photo"]).abs()
    right = (error < 1).to_numpy()
    random = np.random.default_rng(2)
    draws = [right[random.integers(0, len(right), len(right))].mean() for _ in range(DRAWS)]
    low, high = 100 * np.percentile(draws, [2.5, 97.5])
    return (
        f"{100 * right.mean():.0f}% ({low:.0f}-{high:.0f}) within 1 m, "
        f"median error {error.median():.2f} m, {right.sum()} of {len(right)}"
    )


def simple(given: pd.DataFrame) -> dict[str, pd.Series]:
    """Levels that need no radar image."""
    heights = np.arange(0, 25, 0.05)
    shares = [((height - given["level_photo"]).abs() < 1).mean() for height in heights]
    best = heights[np.argmax(shares)]
    return {
        "photo of April 2025": given["level_april_2025"],
        "laser survey of December 2025": given["level_laser"],
        "lowest known position": np.fmin(given["level_april_2025"], given["level_laser"]),
        f"best fixed level, {best:.1f} m": pd.Series(best, given.index),
    }


def answers(test: pd.DataFrame) -> pd.DataFrame:
    """Both readers and the simple answers, the latter on the tanks of the new reader."""
    given = {reader: test[test[f"given_{reader}"]] for reader in READERS}
    levels = {
        "new reader": given["new"]["level_new"],
        "earlier reader": given["old"]["level_old"],
        **simple(given["new"]),
    }
    error = {name: (level - test["level_photo"]).abs().dropna() for name, level in levels.items()}
    return pd.DataFrame(
        {
            "levels": {name: len(size) for name, size in error.items()},
            "median absolute error, m": {name: size.median() for name, size in error.items()},
            "within 1 m, %": {name: 100 * (size < 1).mean() for name, size in error.items()},
        }
    )


def simple_answers(test: pd.DataFrame):
    given = test[test["given_new"]]
    print(f"== simple answers on the {len(given)} tanks of the new reader")
    for name, level in simple(given).items():
        print(f"  {name}: {within(level, given)}")
    moved = given[(given["level_april_2025"] - given["level_photo"]).abs() > MOVED]
    print(f"== {len(moved)} tanks with a roof more than {MOVED:g} m away in April 2025")
    print(f"  new reader: {within(moved['level_new'], moved)}")


def errors(test: pd.DataFrame):
    given = test[test["given_new"]]
    error = given["level_new"] - given["level_photo"]
    large = error[error.abs() >= 1]
    print("== new reader on the test")
    print(f"  {(large < 0).sum()} of {len(large)} errors over 1 m are too low")
    print(f"  {100 * (error.abs() > 3).mean():.0f}% of the levels are more than 3 m off")
    for floor in (5, 15):
        high = error[given["level_photo"] >= floor]
        print(f"  level {floor} m and more: {(high.abs() < 1).sum()} of {len(high)} within 1 m")
    full = test[test["wall"] - test["level_photo"] <= NEARLY_FULL]
    read = full[full["given_new"]]
    low = read["level_photo"] - read["level_new"]
    print(
        f"  nearly full: {len(read)} of {len(full)} got a level, "
        f"{(low > 0).sum()} too low, by {low.min():.1f} to {low.max():.1f} m"
    )


def saved() -> pd.DataFrame:
    table = pd.read_csv(TABLE)
    given = {f"given_{reader}": table[f"given_{reader}"].eq(True) for reader in READERS}
    return table.assign(**given)


def main():
    table = saved()
    development = table[table["set"] == "development"]
    test = table[table["set"] == "test"]
    show(development, "development (Botlek, Umbra)")
    show(test, "test (Europoort, ICEYE)")
    show(test[test["given_old"] & test["given_new"]], "test, tanks read by both")
    simple_answers(test)
    errors(test)
    more = table[table["set"].str.startswith("test")]
    values = numbers(more, "new")
    print(f"== test with the tanks that have no old reading: {values[0]:.0f} of {len(more)} levels")
    print(f"  median absolute {values[2]:.2f} m, {values[3]:.0f}% within 1 m")


if __name__ == "__main__":
    main()
