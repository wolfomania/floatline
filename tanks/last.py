"""The runs of experiments/last_runs.csv and the table that compares their finds."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from tanks import compare, folds, held, score
from tanks.scoring import ROOT

RUNS = ROOT / "experiments" / "last_runs.csv"
FLOOR = 0.05
DRAWS = 4000
CUT_OFF_BUDGET = 50
METRICS = ["found_20", "found_50", "found_100", "found_mean", "found_20_100", "ap"]
METRICS += ["precision", "recall"]


@dataclass(frozen=True)
class Model:
    name: str
    run: str
    tiles: str
    rate: float
    schedule: str
    epochs: int
    seed: int
    group: str


@dataclass(frozen=True)
class Graded(compare.Port):
    """A port whose wrong boxes are sorted, with its counts at one cut-off."""

    found: int
    listed_wrong: int
    levels: np.ndarray  # every wrong score of all ports, sorted


def models(path: Path = RUNS) -> list[Model]:
    """One model per group of each row that is switched on."""
    result = []
    for row in pd.read_csv(path).to_dict("records"):
        groups = [folds.EVERY] if row["groups"] == folds.EVERY else list(row["groups"])
        fields = {key: row[key] for key in ("run", "tiles", "rate", "schedule", "epochs", "seed")}
        result += [
            Model(f"{row['run']}_s{row['seed']}_{group}", group=group, **fields)
            for group in groups
            if row["on"]
        ]
    return result


def labels(path: Path, tune: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ICEYE images that are scored and the tanks on them."""
    places = pd.read_csv(ROOT / "data" / "places.csv")
    roles = ["train", "tune"] if tune else ["train"]
    chosen = places["role"].isin(roles) & places["scene"].str.startswith(folds.SPLIT)
    places = places[chosen].reset_index(drop=True)
    visible = pd.read_csv(path)
    return places, visible[visible["scene"].isin(places["scene"])]


def grade(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame, groups: dict) -> list:
    """Hits and wrong boxes of each port, counted also at the cut-off of the other groups."""
    ports = compare.by_port(places, visible, finds)
    names = sorted(places["port"].unique())
    group = np.array([groups[name] for name in names])
    cut = {}
    for name in set(group):
        others = [port for port, other in zip(ports, group, strict=True) if other != name]
        wrong = np.concatenate([port.wrong for port in others])
        area = sum(port.area_km2 for port in others)
        cut[name] = score.cut_off(wrong, area, CUT_OFF_BUDGET)
    levels = np.sort(np.concatenate([port.wrong for port in ports]))
    return [
        Graded(
            port.hits,
            np.sort(port.wrong),
            port.area_km2,
            int((port.hits > cut[name]).sum()),
            int((port.wrong > cut[name]).sum()),
            levels,
        )
        for port, name in zip(ports, group, strict=True)
    ]


def above(ports: list[Graded], scores: np.ndarray) -> np.ndarray:
    """The number of wrong boxes of the ports over each score."""
    return sum(len(port.wrong) - np.searchsorted(port.wrong, scores, "right") for port in ports)


def cut_offs(ports: list[Graded], budgets) -> np.ndarray:
    """score.cut_offs of the joined wrong boxes, searched in the sorted boxes of each port."""
    area = sum(port.area_km2 for port in ports)
    allowed = np.floor(np.asarray(budgets) * area / 100).astype(int)
    levels = ports[0].levels
    low, high = np.zeros(len(allowed), int), np.full(len(allowed), len(levels))
    while (low < high).any():
        middle = (low + high) // 2
        enough = above(ports, levels[np.minimum(middle, len(levels) - 1)]) <= allowed
        open_ = low < high
        high = np.where(open_ & enough, middle, high)
        low = np.where(open_ & ~enough, middle + 1, low)
    total = sum(len(port.wrong) for port in ports)
    found = levels[np.minimum(low, len(levels) - 1)] if len(levels) else low
    return np.where(total <= allowed, -np.inf, found)


def measured(ports: list[Graded]) -> np.ndarray:
    """The values of METRICS in percent.

    The same as compare.shares and scoring.average_precision, without sorting every wrong box
    again in each draw of the bootstrap.
    """
    hits = np.sort(np.nan_to_num(np.concatenate([port.hits for port in ports]), nan=-np.inf))
    cuts = cut_offs(ports, [*compare.BUDGETS, *compare.RANGE])
    curve = (len(hits) - np.searchsorted(hits, cuts, "right")) / len(hits)
    at, ranged = curve[: len(compare.BUDGETS)], curve[len(compare.BUDGETS) :]
    seen = hits[hits > -np.inf][::-1]
    right = np.arange(1, len(seen) + 1)
    precision = right / (right + above(ports, seen))
    area_under = np.maximum.accumulate(precision[::-1]).sum() / len(hits)
    found = sum(port.found for port in ports)
    boxes = found + sum(port.listed_wrong for port in ports)
    values = [*at, at.mean(), ranged.mean(), area_under]
    values += [found / boxes if boxes else np.nan, found / len(hits)]
    return 100 * np.array(values)


def mean_of(seeds: list[list[Graded]], pick) -> np.ndarray:
    return np.mean([measured([ports[i] for i in pick]) for ports in seeds], axis=0)


def table(runs: dict[str, list[list[Graded]]], draws: int = DRAWS) -> pd.DataFrame:
    """One row per run, then the paired differences with a bootstrap over ports."""
    counts = {len(ports) for seeds in runs.values() for ports in seeds}
    if len(counts) != 1:
        raise ValueError("the runs were searched on different ports")
    count = counts.pop()
    picks = np.random.default_rng(0).integers(count, size=(draws, count))
    values = {name: mean_of(seeds, range(count)) for name, seeds in runs.items()}
    sampled = {
        name: np.array([mean_of(seeds, pick) for pick in picks]) for name, seeds in runs.items()
    }
    rows = [
        {"row": name, "kind": "value", **dict(zip(METRICS, values[name], strict=True))}
        for name in runs
    ]
    for first, second in combinations(runs, 2):
        gains = sampled[second] - sampled[first]
        low, high = np.nanpercentile(gains, compare.INTERVAL, axis=0)
        for kind, found in zip(
            ("difference", "low", "high"), (values[second] - values[first], low, high), strict=True
        ):
            rows.append(
                {"row": f"{second} - {first}", "kind": kind}
                | dict(zip(METRICS, found, strict=True))
            )
    return pd.DataFrame(rows).round(2)


def joined(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([held.saved(path, FLOOR) for path in paths], ignore_index=True)


def of_runs(folder: Path, path: Path = RUNS) -> dict[str, list[pd.DataFrame]]:
    """The finds of every run that has all its models searched, one table per seed."""
    found = {}
    for model in models(path):
        if model.group == folds.EVERY:
            continue
        found.setdefault(model.run, {}).setdefault(model.seed, []).append(
            folder / model.name / "finds.csv"
        )
    result = {}
    for run, seeds in found.items():
        missing = [str(file) for files in seeds.values() for file in files if not file.exists()]
        if missing:
            print(f"{run} is left out, {len(missing)} of its models have no finds")
            continue
        result[run] = [joined(files) for files in seeds.values()]
    return result


def of_halves(name: str, cache: Path = ROOT / "cache") -> list[pd.DataFrame]:
    """The saved finds of an earlier run of two halves, one table per seed."""
    result = []
    for suffix in ("_s0", "_s1", "_s2"):
        files = [cache / f"finds_{name}{suffix}_fold{half}_train.csv" for half in (0, 1)]
        packed = [file.with_name(f"{file.name}.gz") for file in files]
        files = [f if f.exists() else p for f, p in zip(files, packed, strict=True)]
        if all(file.exists() for file in files):
            result.append(joined(files))
    if not result:
        raise FileNotFoundError(f"no finds of {name} in {cache}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finds", type=Path, help="folder with one folder per model")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--halves", nargs="+", help="score saved runs of two halves instead")
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "visible.csv")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--out", type=Path, help="write the table as CSV")
    options = parser.parse_args()
    if bool(options.finds) == bool(options.halves):
        parser.error("give --finds or --halves")
    places, visible = labels(options.labels, tune=not options.halves)
    groups = pd.read_csv(ROOT / "data" / "folds.csv").set_index("port")["group"].to_dict()
    if options.halves:
        found = {name: of_halves(name) for name in options.halves}
    else:
        found = of_runs(options.finds, options.runs)
    runs = {
        name: [grade(places, visible, finds, groups) for finds in seeds]
        for name, seeds in found.items()
    }
    if not runs:
        raise SystemExit("no run to score")
    result = table(runs, options.draws)
    ports, tanks = len(places["port"].unique()), int(visible["counts"].sum())
    print(f"{len(places)} images, {ports} ports, {tanks} counted tanks, {options.draws} draws")
    print(result.to_string(index=False))
    if options.out:
        result.to_csv(options.out, index=False)


if __name__ == "__main__":
    main()
