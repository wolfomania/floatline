"""The test of the finder against the ring search."""

import argparse
import json
from pathlib import Path

import pandas as pd

from study import fuse, paired, scoring
from study.held import average, reachable
from tanks import compare, dataset
from tanks.render import PIXEL

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
HOME = ROOT / "experiments" / "exam"
RESULT = HOME / "result.json"
TEST = "test"
RING = "ring search"
RING_RUN = "simple"
FINDER = "finder"
FLOOR = 0.05
BUDGET = 100
SMALL = (20, 30)
TARGET_SHARE = 80
TARGET_GAIN = 10
KEYS = [*map(str, compare.BUDGETS), f"{compare.RANGE[0]}-{compare.RANGE[-1]}"]
FOUND = [*[f"found_{budget}" for budget in compare.BUDGETS], "found_20_100"]
MAX_EMPTY_ACCEPTED = 0.1
ANSWERS = ("yes", "no", "unsure")


def with_rejected(
    visible: pd.DataFrame, mapped: pd.DataFrame, errors: pd.DataFrame
) -> pd.DataFrame:
    keys = ["scene", "osm_id"]
    listed = pd.MultiIndex.from_frame(visible[keys]).isin(pd.MultiIndex.from_frame(errors[keys]))
    would = visible["osm_id"].isin(mapped.loc[dataset.countable(mapped), "osm_id"])
    return visible.assign(counts=visible["counts"] | (listed & would))


def read_finds(path: str | Path) -> pd.DataFrame:
    finds = pd.read_csv(path)
    row, col, radius = dataset.base(finds[["left", "top", "right", "bottom"]].to_numpy(float))
    return finds.assign(row=row, col=col, radius=radius)


def guard(roles: list[str], allowed: bool) -> None:
    if TEST not in roles:
        return
    if not allowed:
        raise SystemExit("images of role test need --exam")
    if len(roles) > 1:
        raise SystemExit("role test is run alone")
    if RESULT.exists():
        raise SystemExit(f"the test has a result already: {RESULT.relative_to(ROOT)}")


def tables(roles: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    places = pd.read_csv(DATA / "places.csv")
    places = places[places["role"].isin(roles)].reset_index(drop=True)
    visible = pd.read_csv(DATA / "visible.csv")
    return places, visible[visible["scene"].isin(places["scene"])].reset_index(drop=True)


def left_out(roles: list[str]) -> dict:
    scenes = pd.read_csv(DATA / "scenes.csv")
    scenes = set(scenes.loc[scenes["role"].isin(roles), "scene"])
    aligned = scenes & set(pd.read_csv(DATA / "places.csv")["scene"])
    readers = (scenes - aligned) & set(pd.read_csv(DATA / "left_out.csv")["scene"])
    return {
        "of": len(scenes),
        "used": len(aligned),
        "without_certain_alignment": len(scenes - aligned - readers),
        "left_out_by_readers": len(readers),
    }


def source(cache: Path, run: str, role: str, fold: int | None) -> Path:
    half = "" if fold is None or run == RING_RUN else f"_fold{fold}"
    return cache / f"finds_{run}{half}_{role}.csv"


def read(path: Path) -> pd.DataFrame:
    finds = pd.read_csv(path)
    return read_finds(path) if "left" in finds else finds


def methods(
    places: pd.DataFrame, seeds: list[str], fold: int | None, work: Path, cache: Path | None = None
) -> dict[str, pd.DataFrame]:
    cache = cache or CACHE
    roles = sorted(places["role"].unique())
    work.mkdir(parents=True, exist_ok=True)
    parts = {name: [] for name in (FINDER, *seeds, RING)}
    for role in roles:
        fused = work / f"finds_{FINDER}_{role}.csv"
        fuse.write([source(cache, seed, role, fold) for seed in seeds], fused)
        parts[FINDER].append(read(fused))
        for seed in seeds:
            parts[seed].append(read(source(cache, seed, role, fold)))
        parts[RING].append(read(source(cache, RING_RUN, role, fold)))
    result = {}
    for name, found in parts.items():
        finds = pd.concat(found, ignore_index=True)
        finds = finds[finds["scene"].isin(places["scene"])].reset_index(drop=True)
        missing = sorted(set(places["scene"]) - set(finds["scene"]))
        if missing:
            raise SystemExit(f"{name} has no finds on {', '.join(missing)}")
        result[name] = finds
    return result


def of_size(visible: pd.DataFrame, low: float, high: float) -> pd.DataFrame:
    diameter = 2 * visible["radius"] * PIXEL
    return visible.assign(counts=visible["counts"] & (diameter >= low) & (diameter < high))


def shares(port: compare.Port) -> dict:
    values = compare.shares([port]) if len(port.hits) else [None] * len(FOUND)
    return {"tanks": len(port.hits)} | dict(zip(FOUND, map(scoring.percent, values), strict=True))


def port_measures(port: compare.Port) -> dict:
    precision = scoring.average_precision(port.hits, port.wrong) if len(port.hits) else None
    return shares(port) | {"average_precision": scoring.percent(precision)}


def measures(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame) -> dict:
    port = scoring.pool(places, visible, finds)
    result = scoring.port_scores(port, scored=False)
    del result["precision_at_score"], result["recall_at_score"]
    small = scoring.pool(places, of_size(visible, *SMALL), finds)
    result["tanks_20_30_m"] = shares(small)
    result["ports"] = {
        name: port_measures(scoring.pool(images, visible, finds))
        for name, images in places.groupby("port")
    }
    return result | scoring.curves(port)


def paired_shares(places, visible, ring: pd.DataFrame, finder: pd.DataFrame) -> dict:
    ring, finder = (reachable(places, visible, finds) for finds in (ring, finder))
    values = 100 * paired.compare(places, visible, ring, finder)
    columns = {"ring search": "first", "finder": "second"}
    columns |= {name: name for name in ("difference", "low", "high")}
    return {
        key: {name: round(float(values.loc[key, column]), 2) for name, column in columns.items()}
        for key in KEYS
    }


def targets(difference: dict) -> dict:
    return {
        key: {
            "at_least_8_of_10": row["finder"] >= TARGET_SHARE,
            "10_points_over_ring_search": row["difference"] >= TARGET_GAIN,
            "interval_above_zero": row["low"] > 0,
        }
        for key, row in difference.items()
    }


def block(places: pd.DataFrame, visible: pd.DataFrame, found: dict[str, pd.DataFrame]) -> dict:
    difference = paired_shares(places, visible, found[RING], found[FINDER])
    return {
        "methods": {name: measures(places, visible, finds) for name, finds in found.items()},
        "finder_minus_ring_search": difference,
        "targets": targets(difference),
    }


def both_sets(places, visible, found: dict[str, pd.DataFrame]) -> dict:
    errors = pd.read_csv(DATA / "label_errors.csv")
    mapped = pd.read_csv(DATA / "tanks.csv")
    return {
        "after_label_check": block(places, visible, found),
        "all_mapped": block(places, with_rejected(visible, mapped, errors), found),
    }


def joined(key: pd.DataFrame, answers: dict[str, pd.DataFrame]) -> pd.DataFrame:
    table = key
    for name, given in answers.items():
        given = given.assign(**{name: given["answer"].str.strip().str.lower()})
        if given["number"].duplicated().any() or set(given["number"]) != set(key["number"]):
            raise SystemExit(f"reader {name} does not answer every number exactly once")
        if not given[name].isin(ANSWERS).all():
            raise SystemExit(f"reader {name} has an answer outside {ANSWERS}")
        table = table.merge(given[["number", name]], on="number")
    return table


def kappa(first: pd.Series, second: pd.Series) -> float:
    observed = (first == second).mean()
    chance = sum((first == x).mean() * (second == x).mean() for x in set(first) | set(second))
    return 1.0 if chance == 1 else float((observed - chance) / (1 - chance))


def judge(table: pd.DataFrame, names: list[str]) -> tuple[set[int], dict]:
    """Groups that both readers call a tank, and how the readers did on the controls."""
    summary = {"crops": table["kind"].value_counts().to_dict(), "readers": {}}
    for name in names:
        accepted = {
            kind: scoring.percent((table.loc[table["kind"] == kind, name] == "yes").mean())
            for kind in ("tank", "empty")
        }
        if accepted["empty"] > 100 * MAX_EMPTY_ACCEPTED:
            raise SystemExit(f"reader {name} accepts {accepted['empty']}% of the empty places")
        summary["readers"][name] = {
            "known_tanks_yes": accepted["tank"],
            "empty_places_yes": accepted["empty"],
        }
    first, second = (table[name] for name in names)
    summary["agreement"] = scoring.percent((first == second).mean())
    summary["kappa"] = round(kappa(first, second), 2)
    real = table[(table["kind"] == "box") & (table[names] == "yes").all(axis=1)]
    return set(real["group"].astype(int)), summary


def result(roles: list[str], seeds: list[str], folds: list[int | None], out: Path) -> dict:
    places, visible = tables(roles)
    halves = []
    for fold in folds:
        found = methods(places, seeds, fold, out / f"fold{fold}" if fold is not None else out)
        halves.append(both_sets(places, visible, found))
    return {
        "roles": roles,
        "seeds": seeds,
        "label_commit": scoring.LABEL_COMMIT,
        "images": left_out(roles),
        "before": average(halves) if len(halves) > 1 else halves[0],
    }


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs=3, required=True, help="run names, as in finds_*")
    parser.add_argument("--role", nargs="+", default=[TEST])
    parser.add_argument("--exam", action="store_true", help="needed for role test")
    parser.add_argument("--fold", type=int, nargs="+", help="halves to average, not for test")
    parser.add_argument("--out", type=Path, default=CACHE / "exam" / "dry")
    options = parser.parse_args(arguments)
    guard(options.role, options.exam)
    test = TEST in options.role
    if test and options.fold:
        parser.error("role test takes no --fold")
    out = CACHE / "exam" / TEST if test else options.out
    record = result(options.role, options.seeds, options.fold or [None], out)
    target = RESULT if test else out / "result.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
