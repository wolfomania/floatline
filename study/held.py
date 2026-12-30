"""Score and report runs that hold out one half of the training ports at a time."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from study import paired
from study.markdown import picture, spread, table
from study.scoring import (
    BOXES,
    BUDGETS,
    CURVE_BUDGETS,
    LABEL_COMMIT,
    LABEL_VERSION,
    PORTS,
    ROOT,
    development_scores,
    percent,
)
from tanks import compare, dataset, score

KEYS = [*[str(budget) for budget in BUDGETS], f"{compare.RANGE[0]}-{compare.RANGE[-1]}"]
FOUND = [*[f"found_{budget}" for budget in BUDGETS], "found_20_100"]
NAMES = {"tianjin": "Tianjin", "rotterdam": "Europoort"}


def path(record: dict, fold: int, role: str):
    """A run without training has one set of finds on the development images."""
    half = f"_fold{fold}" if record.get("satellites", True) or role == "train" else ""
    found = ROOT / "cache" / f"finds_{record['volume_name']}{half}_{role}.csv"
    packed = found.with_name(f"{found.name}.gz")
    return packed if packed.exists() and not found.exists() else found


def complete(record: dict) -> bool:
    roles = ["train", *PORTS.values()]
    return all(path(record, fold, role).exists() for fold in record["halves"] for role in roles)


@lru_cache(maxsize=16)
def saved(source: Path, floor: float) -> pd.DataFrame:
    found = pd.read_csv(source, dtype={"scene": "category"})
    if "left" in found:
        row, col, radius = dataset.base(found[BOXES].to_numpy(float))
        found = found.assign(row=row, col=col, radius=radius)
    found = found.astype({"scene": str})
    return found[found["score"] >= floor].reset_index(drop=True)


def finds(record: dict, fold: int, role: str) -> pd.DataFrame:
    return saved(path(record, fold, role), record["settings"]["score_threshold"])


def reachable(places: pd.DataFrame, visible: pd.DataFrame, found: pd.DataFrame) -> pd.DataFrame:
    """Drop the finds that no cut-off of a resample of the ports can reach."""
    ports = places.groupby("port")["area_km2"].sum()
    wrong = int(max(CURVE_BUDGETS) * len(ports) * ports.max() / 100) + 1
    tanks = visible["scene"].value_counts()
    ordered = found.sort_values("score", ascending=False, kind="stable")
    rank = ordered.groupby("scene").cumcount()
    return ordered[rank < wrong + ordered["scene"].map(tanks).fillna(0)]


def joined(record: dict, places: pd.DataFrame, visible: pd.DataFrame) -> pd.DataFrame:
    parts = [finds(record, fold, "train") for fold in record["halves"]]
    return reachable(places, visible, pd.concat(parts, ignore_index=True))


def average(parts: list):
    first = parts[0]
    if isinstance(first, dict):
        return {key: average([part[key] for part in parts]) for key in first}
    if isinstance(first, list):
        return [average(list(values)) for values in zip(*parts, strict=True)]
    if isinstance(first, str) or any(part is None for part in parts):
        return first
    if all(part == first for part in parts):
        return first
    return round(float(np.mean(parts)), 2)


def held_scores(places: pd.DataFrame, visible: pd.DataFrame, found: pd.DataFrame) -> dict:
    ports = compare.by_port(places, visible, found)
    hits = np.concatenate([port.hits for port in ports])
    wrong = np.concatenate([port.wrong for port in ports])
    area = sum(port.area_km2 for port in ports)
    result = {"images": len(places), "tanks": len(hits), "area_km2": round(area, 2)}
    result |= dict(zip(FOUND, map(percent, compare.shares(ports)), strict=True))
    curve = score.curve(hits, wrong, area, CURVE_BUDGETS)
    return result | {"found_curve": [percent(share) for share in curve]}


def differences(places, visible, first: list[pd.DataFrame], second) -> dict:
    gains = 100 * paired.compare(places, visible, first, second)
    columns = ["difference", "low", "high"]
    return {key: {c: round(float(gains.loc[key, c]), 2) for c in columns} for key in KEYS}


def partners(record: dict, records: list[dict]) -> list[dict]:
    """The run of the same seed, or all seeds for a run that combines them."""
    if "compare_with" not in record:
        return []
    group = [other for other in records if other.get("group") == record["compare_with"]]
    if record.get("combines"):
        return group
    seed = record["settings"]["seed"]
    same = [other for other in group if other["settings"]["seed"] == seed]
    if not same:
        raise ValueError(f"{record['run']}: no {record['compare_with']} run of seed {seed}")
    return same


def compared(record: dict, records: list[dict], places, visible, found: pd.DataFrame) -> dict:
    others = partners(record, records)
    if not others or not all(complete(other) for other in others):
        return {}
    firsts = [joined(other, places, visible) for other in others]
    names = {"run": ", ".join(other["run"] for other in others)}
    if record.get("combines"):
        names["seeds"] = [other["settings"]["seed"] for other in others]
    return {"compared": names | differences(places, visible, firsts, found)}


def seed_mean(members: list[dict], records: list[dict], places, visible) -> dict:
    """Three seeds against their bases, all resampled over the same ports."""
    members = sorted(members, key=lambda member: member["settings"]["seed"])
    if len(members) != 3 or any("compare_with" not in m or m.get("combines") for m in members):
        return {}
    others = [partners(member, records)[0] for member in members]
    if not all(complete(run) for run in [*members, *others]):
        return {}
    firsts, seconds = ([joined(run, places, visible) for run in side] for side in (others, members))
    names = {
        "seeds": [member["settings"]["seed"] for member in members],
        "runs": [member["run"] for member in members],
        "bases": list(dict.fromkeys(member["compare_with"] for member in members)),
    }
    return {"mean_of_seeds": names | differences(places, visible, firsts, seconds)}


def seed_group(record: dict, records: list[dict]) -> list[dict]:
    """The runs of a recipe, for the record that carries their mean: the one of seed 0."""
    if not record.get("group") or record["settings"].get("seed") != 0:
        return []
    return [other for other in records if other.get("group") == record["group"]]


def labels_of(records: list[dict]) -> tuple[int, str]:
    """The label version and commit of the held-out numbers, one for all records."""
    current = (LABEL_VERSION, LABEL_COMMIT)
    scored = [record["held_out"] for record in records if record.get("held_out")]
    stated = {(s["label_version"], s["label_commit"]) for s in scored if "label_commit" in s}
    if any("label_commit" not in s for s in scored):
        stated.add(current)
    if len(stated) > 1:
        raise ValueError(f"held-out records use two label versions: {sorted(stated)}")
    return stated.pop() if stated else current


def score_record(
    record: dict, records: list[dict], places, visible, labels=(LABEL_VERSION, LABEL_COMMIT)
) -> dict | None:
    """Score on places and visible, which the caller reads at the commit named in labels."""
    if not complete(record):
        return None
    pool = places[(places["role"] == "train") & places["scene"].str.startswith("ICEYE")]
    found = joined(record, pool, visible)
    record["held_out"] = dict(zip(("label_version", "label_commit"), labels, strict=True))
    record["held_out"] |= held_scores(pool, visible, found)
    record["held_out"] |= compared(record, records, pool, visible, found)
    record["held_out"] |= seed_mean(seed_group(record, records), records, pool, visible)
    halves = [
        development_scores(
            places,
            visible,
            {port: finds(record, fold, role) for port, role in PORTS.items()},
            scored=bool(record.get("satellites", True)),
        )
        for fold in record["halves"]
    ]
    record["scores"] = average(halves) | {"label_commit": labels[1]}
    return record


def recipes(records: list[dict]) -> list[tuple[str, list[dict]]]:
    found = {}
    for record in records:
        found.setdefault(record.get("group") or record["run"], []).append(record)
    return list(found.items())


def development(members: list[dict], port: str) -> str | None:
    scores = [m.get("scores", {}).get("ports", {}).get(port, {}) for m in members]
    return spread([s.get("found_20_100") for s in scores])


def recipe_table(records: list[dict]) -> str:
    rows = [
        [name, members[0].get("summary") or members[0].get("change")]
        for name, members in recipes(records)
    ]
    return table(["run", "what it is"], rows)


def shared(records: list[dict]) -> str:
    records = [record for record in records if record.get("satellites", True)]
    settings = records[0]["settings"]
    return (
        "Each seed trains two models, one per half of the training ports (data/folds.csv), and "
        "each model is scored on the ports it did not see. Finds are kept from score "
        f"{settings['score_threshold']}; models are trained on {records[0]['gpu']} unless the "
        "table of settings says otherwise. The ring search has no training and one run."
    )


def gains_cells(gain: dict) -> list[str]:
    values = [gain[key] for key in KEYS]
    return [f"{v['difference']:+.2f} ({v['low']:.2f} to {v['high']:.2f})" for v in values]


def gain_rows(name: str, members: list[dict]) -> list[list]:
    rows = []
    for member in members:
        gain = member["held_out"].get("compared")
        if gain:
            seeds = gain.get("seeds")
            seed = f"average of {', '.join(map(str, seeds))}" if seeds else None
            seed = seed or member["settings"]["seed"]
            rows.append([name, seed, member["compare_with"], *gains_cells(gain)])
    for member in members:
        mean = member["held_out"].get("mean_of_seeds")
        if mean:
            bases = ", ".join(mean["bases"])
            rows.append([name, f"mean of {len(mean['seeds'])} seeds", bases, *gains_cells(mean)])
    return rows


def results(records: list[dict]) -> list[str]:
    scored = [record for record in records if record.get("held_out")]
    if not scored:
        return []
    header = ["run", "seeds", *[f"held-out {budget}" for budget in BUDGETS], "held-out 20-100"]
    header += [f"{name} 20-100" for name in NAMES.values()]
    rows, gains = [], []
    for name, members in recipes(scored):
        cells = [spread([m["held_out"].get(key) for m in members]) for key in FOUND]
        ports = [development(members, port) for port in NAMES]
        combines = members[0].get("combines")
        seeds = f"{len(combines)} combined" if combines else len(members)
        seeds = seeds if members[0].get("satellites", True) else "-"
        rows.append([name, seeds, *cells, *ports])
        gains += gain_rows(name, members)
    first = scored[0]["held_out"]
    lead = (
        f"Held-out: both halves joined, {first['images']} ICEYE training images, "
        f"{first['tanks']:,} counted tanks, % found at 20, 50 and 100 wrong boxes per 100 km². "
        "Tianjin and Europoort (the two Rotterdam images): the mean of the two half models."
    )
    caption = (
        "Share of held-out tanks found against allowed wrong boxes, log scale. Each panel: one "
        "recipe in colour against the base in its title; thick line the mean over seeds, thin "
        "lines the seeds."
    )
    parts = [picture("held_out", caption), lead, table(header, rows)]
    parts += [recipe_table(scored), shared(scored)]
    if gains:
        note = (
            "Difference to the base named in the row, percentage points, with the bootstrap "
            "interval: the base run of the same seed, or the average of its seeds. Mean of 3 "
            "seeds: the differences of the seeds averaged, with one bootstrap over ports that "
            "resamples all seeds together."
        )
        parts += [note, table(["run", "seed", "base", *KEYS], gains)]
    return parts


def models(records: list[dict]) -> list[dict]:
    result = []
    for record in records:
        history = ROOT / "results" / "training" / f"{record['run']}.csv"
        if not history.exists():
            continue
        for half, epochs in pd.read_csv(history).groupby("half"):
            result.append(
                {
                    **record,
                    "run": f"{record['run']} half {half}",
                    "half": int(half),
                    "history": epochs.drop(columns="half").to_dict("records"),
                }
            )
    return result


def span(values: list) -> str | None:
    known = [value for value in values if value is not None]
    if not known:
        return None
    low, high = min(known), max(known)
    return str(low) if low == high else f"{low}-{high}"


def listed(members: list[dict], key: str) -> str:
    return ", ".join(dict.fromkeys(str(member["settings"][key]) for member in members))


def unrecorded(name: str, halves: list[dict]) -> str | None:
    """Say how many models the minutes of a recipe are from, where only some have them."""
    known = sum("training_minutes" in half for half in halves)
    if known in (0, len(halves)):
        return None
    return f"Minutes of {name} are of {known} of its {len(halves)} models."


def machines(records: list[dict]) -> list[tuple[str, list[dict]]]:
    """One entry per recipe, split where its seeds differ in machine or batch."""
    result = []
    for name, members in recipes(records):
        found = {}
        for member in members:
            keys = ("precision", "batch_size", "gradient_accumulation")
            key = (member["gpu"], *[member["settings"][k] for k in keys])
            found.setdefault(key, []).append(member)
        for part in found.values():
            seeds = [str(member["settings"].get("seed")) for member in part]
            suffix = f", seed{'s' * (len(seeds) > 1)} {', '.join(seeds)}"
            result.append((name + suffix * (len(found) > 1), part))
    return result


def every(halves: list[dict], key: str) -> str:
    return ", ".join(dict.fromkeys(str(half[key]) for half in halves))


def tiles_of(halves: list[dict]) -> str:
    """The tiles per half, split by satellite for a run that sets the share of each."""
    total = every(halves, "tiles")
    if "iceye_tiles" not in halves[0]:
        return total
    others = [half | {"umbra_tiles": half["tiles"] - half["iceye_tiles"]} for half in halves]
    return f"{total} (ICEYE {every(halves, 'iceye_tiles')}; Umbra {every(others, 'umbra_tiles')})"


def settings(records: list[dict]) -> list[str]:
    rows = []
    records = [record for record in records if record.get("satellites", True)]
    for name, members in machines(records):
        halves = [half for member in members for half in member["half_runs"]]
        cells = [name, members[0]["search"]]
        cells += [every(halves, "training_images"), every(halves, "iceye_images")]
        cells += [tiles_of(halves), every(halves, "boxes")]
        cells.append(span([half.get("training_minutes") for half in halves]))
        cells.append(span([half.get("search_minutes") for half in halves]))
        cells.append(", ".join(dict.fromkeys(member["gpu"] for member in members)))
        keys = ("precision", "batch_size", "gradient_accumulation")
        rows.append([*cells, *[listed(members, key) for key in keys]])
    header = ["run", "search", "images", "of them ICEYE", "tiles", "boxes"]
    header += ["training minutes", "search minutes", "GPU", "mixed precision"]
    header += ["batch size", "accumulation steps"]
    note = "flip has no training of its own; the search minutes of base cover both searches."
    names = [name for name, _ in recipes(records)]
    notes = [note] if "flip" in names else []
    for name, members in recipes(records):
        if members[0].get("combines"):
            notes.append(
                f"{name} has no training of its own and searches each image with "
                f"{len(members[0]['combines'])} models."
            )
    for name, members in recipes(records):
        halves = [half for member in members for half in member["half_runs"]]
        notes += [text for text in [unrecorded(name, halves)] if text]
    lead = " ".join(["Settings per model.", *notes])
    return [lead, table(header, rows)]
