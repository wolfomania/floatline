"""The test of the finder against the ring search, and the blind check of the unmatched boxes."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from tanks import compare, dataset, fuse, score, scoring
from tanks.held import average, reachable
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
SEED = 20261228
CONTROL_SHARE = 0.25
FEWEST_CONTROLS = 20
NEAR_EMPTY = (150, 600)
MAX_EMPTY_ACCEPTED = 0.1
ANSWERS = ("yes", "no", "unsure")
TOP = 2.5
SIDE = 260
RADII_SHOWN = 6
CELL = 390
GAP = 8
ACROSS = 4
ORANGE = (255, 107, 44)
POOL = ["method", "find", "scene", "row", "col", "radius", "score"]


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
    return dataset.read_finds(path) if "left" in finds else finds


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


def paired(places, visible, ring: pd.DataFrame, finder: pd.DataFrame) -> dict:
    ring, finder = (reachable(places, visible, finds) for finds in (ring, finder))
    values = 100 * compare.compare(places, visible, ring, finder)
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
    difference = paired(places, visible, found[RING], found[FINDER])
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
        "all_mapped": block(places, dataset.with_rejected(visible, mapped, errors), found),
    }


def unmatched(
    places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame, budget: float = BUDGET
) -> pd.DataFrame:
    """Boxes that match no tank, down to the cut-off, without second boxes on listed tanks."""
    parts = []
    for scene in places["scene"]:
        tanks = visible[visible["scene"] == scene]
        found = finds[finds["scene"] == scene]
        free = np.ones(len(found), bool)
        taken = scoring.pairs(tanks, found)
        free[taken[taken >= 0]] = False
        spots = found[["row", "col"]].to_numpy(float)
        where, radius = (tanks[["row", "col"]].to_numpy(float), tanks["radius"].to_numpy(float))
        parts.append(found[free].assign(on_tank=score.within(where, radius, spots)[free]))
    wrong = pd.concat(parts)
    limit = score.cut_off(wrong["score"].to_numpy(float), places["area_km2"].sum(), budget)
    chosen = wrong[~wrong["on_tank"] & (wrong["score"] > limit)]
    return chosen.assign(find=chosen.index)


def pool(
    places: pd.DataFrame, visible: pd.DataFrame, found: dict, budget: float = BUDGET
) -> pd.DataFrame:
    """Boxes of all methods, shuffled; boxes that overlap share one group and one crop."""
    boxes = pd.concat(
        [
            unmatched(places, visible, finds, budget).assign(method=name)
            for name, finds in found.items()
        ],
        ignore_index=True,
    )[POOL]
    boxes = boxes.iloc[np.random.default_rng(SEED).permutation(len(boxes))].reset_index(drop=True)
    boxes["group"], count = 0, 0
    for _, rows in boxes.groupby("scene"):
        row, col, radius = (rows[name].to_numpy(float) for name in ("row", "col", "radius"))
        squares = np.column_stack([col - radius, row - radius, col + radius, row + radius])
        order = list(range(len(rows)))
        for members in fuse.group(squares.tolist(), order, order, fuse.CELL):
            boxes.loc[rows.index[members], "group"] = count
            count += 1
    return boxes


def plan(places: pd.DataFrame, visible: pd.DataFrame, pooled: pd.DataFrame) -> list[dict]:
    rng = np.random.default_rng(SEED)
    crops = pooled.drop_duplicates("group")[["scene", "row", "col", "radius", "group"]]
    wanted = max(FEWEST_CONTROLS, round(CONTROL_SHARE * len(crops)))
    counted = visible[visible["counts"].astype(bool)]
    picks = rng.choice(len(counted), min(wanted, len(counted)), replace=False)
    tanks = counted.iloc[picks][["scene", "row", "col", "radius"]]
    items = pd.concat([crops.assign(kind="box"), tanks.assign(kind="tank", group=-1)])
    scenes = sorted(counted["scene"].unique())
    empties = rng.multinomial(wanted, np.full(len(scenes), 1 / len(scenes)))
    empties = dict(zip(scenes, empties.tolist(), strict=True))
    jobs = []
    for index, scene in enumerate(sorted(set(items["scene"]) | set(empties))):
        jobs.append(
            {
                "scene": scene,
                "items": items[items["scene"] == scene].to_dict("records"),
                "known": visible[visible["scene"] == scene].to_dict("records"),
                "empties": empties.get(scene, 0),
                "seed": [SEED, index],
            }
        )
    return jobs


def window(row: float, col: float, radius: float) -> tuple[int, int, int]:
    side = int(max(SIDE, RADII_SHOWN * radius))
    middle = row - (TOP - 1) / 2 * radius
    return int(middle - side / 2), int(col - side / 2), side


def covered(image: np.ndarray, row: float, col: float, radius: float) -> bool:
    top, left, side = window(row, col, radius)
    if top < 0 or left < 0 or top + side > image.shape[0] or left + side > image.shape[1]:
        return False
    return (image[top : top + side, left : left + side] > 0).mean() > 0.99


def overlaps(row: float, col: float, radius: float, known: pd.DataFrame) -> bool:
    beside = np.abs(known["col"] - col) < known["radius"] + radius
    above = (known["row"] + known["radius"] > row - TOP * radius) & (
        row + radius > known["row"] - TOP * known["radius"]
    )
    return bool((beside & above).any())


def empty_place(
    image: np.ndarray, known: pd.DataFrame, rng, size: float | None = None
) -> dict | None:
    counted = known[known["counts"].astype(bool)]
    anchors = counted if len(counted) else known
    for _ in range(100000):
        tank = anchors.iloc[rng.integers(len(anchors))]
        radius = size or counted["radius"].iloc[rng.integers(len(counted))]
        step, angle = rng.uniform(*NEAR_EMPTY), rng.uniform(0, 2 * np.pi)
        row, col = tank["row"] + step * np.sin(angle), tank["col"] + step * np.cos(angle)
        if not overlaps(row, col, radius, known) and covered(image, row, col, radius):
            return {"row": float(row), "col": float(col), "radius": float(radius)}
    return None


def cut(image: np.ndarray, row: float, col: float, radius: float) -> np.ndarray:
    top, left, side = window(row, col, radius)
    crop = np.zeros((side, side), "uint8")
    first_row, first_col = max(top, 0), max(left, 0)
    part = image[first_row : top + side, first_col : left + side]
    rows, cols = first_row - top, first_col - left
    crop[rows : rows + part.shape[0], cols : cols + part.shape[1]] = part
    return crop


def picture(image: np.ndarray, row: float, col: float, radius: float) -> Image.Image:
    grey = np.clip((cut(image, row, col, radius).astype(float) - 40) / 175 * 255, 0, 255)
    cell = Image.fromarray(grey.astype("uint8")).resize((CELL, CELL), Image.LANCZOS).convert("RGB")
    top, left, side = window(row, col, radius)
    scale = CELL / side
    ImageDraw.Draw(cell).rectangle(
        [
            (col - radius - left) * scale,
            (row - TOP * radius - top) * scale,
            (col + radius - left) * scale,
            (row + radius - top) * scale,
        ],
        outline=ORANGE,
        width=1,
    )
    return cell


def crops_of(image: np.ndarray, job: dict) -> list[tuple[dict, bytes]]:
    known = pd.DataFrame(job["known"])
    rng = np.random.default_rng(job["seed"])
    items = list(job["items"])
    empties = job["empties"]
    for size in [None] * empties if isinstance(empties, int) else empties:
        place = empty_place(image, known, rng, size)
        if place:
            items.append({"scene": job["scene"], "kind": "empty", "group": -1, **place})
    result = []
    for item in items:
        packed = io.BytesIO()
        picture(image, item["row"], item["col"], item["radius"]).save(packed, "PNG")
        result.append((item, packed.getvalue()))
    return result


def tag(cell: Image.Image, number: int) -> Image.Image:
    draw = ImageDraw.Draw(cell)
    draw.rectangle([0, 0, 44, 20], fill=(0, 0, 0))
    draw.text((5, 3), str(number), fill=(120, 255, 120), font_size=14)
    return cell


def paste(cells: list[Image.Image]) -> Image.Image:
    step = CELL + GAP
    sheet = Image.new("RGB", (step * ACROSS - GAP, step * ACROSS - GAP), (255, 255, 255))
    for index, cell in enumerate(cells):
        sheet.paste(cell, (step * (index % ACROSS), step * (index // ACROSS)))
    return sheet


def lay(crops: list[tuple[dict, bytes]], pooled: pd.DataFrame, folder: Path) -> dict:
    sheets, key = folder / "reader" / "sheets", folder / "key"
    sheets.mkdir(parents=True)
    key.mkdir(exist_ok=True)
    order = np.random.default_rng(SEED).permutation(len(crops))
    rows, cells = [], []
    for number, index in enumerate(order):
        item, packed = crops[index]
        rows.append({"number": number, **item})
        cells.append(tag(Image.open(io.BytesIO(packed)).convert("RGB"), number))
    size = ACROSS**2
    for start in range(0, len(cells), size):
        paste(cells[start : start + size]).save(sheets / f"sheet_{start // size:03d}.png")
    table = pd.DataFrame(rows)
    table.to_csv(key / "key.csv", index=False)
    pooled.to_csv(key / "pool.csv", index=False)
    kinds = table["kind"].value_counts().to_dict()
    return kinds | {"sheets": -(-len(cells) // size)}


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


def judged(found: dict, pooled: pd.DataFrame, saved: pd.DataFrame, real: set[int]) -> dict:
    """The finds without the boxes that stand on a tank missing from the map."""
    keys = ["method", "find", "scene", "group"]
    same = len(pooled) == len(saved) and (pooled[keys].to_numpy() == saved[keys].to_numpy()).all()
    if not same or not np.allclose(pooled["score"], saved["score"]):
        raise SystemExit("the finds differ from those of the crops")
    gone = pooled[pooled["group"].isin(real)]
    return {
        name: finds.drop(index=gone.loc[gone["method"] == name, "find"])
        for name, finds in found.items()
    }


def judgement(places, visible, found: dict, folder: Path, answers: dict[str, Path]) -> dict:
    saved = pd.read_csv(folder / "key" / "pool.csv")
    key = pd.read_csv(folder / "key" / "key.csv")
    table = joined(key, {name: pd.read_csv(path) for name, path in answers.items()})
    real, summary = judge(table, list(answers))
    pooled = pool(places, visible, found)
    cleared = judged(found, pooled, saved, real)
    summary["boxes"] = {
        name: {
            "judged": int((pooled["method"] == name).sum()),
            "tanks": len(found[name]) - len(cleared[name]),
        }
        for name in found
    }
    return {"readers": summary} | {"after": both_sets(places, visible, cleared)}


def result(
    roles: list[str],
    seeds: list[str],
    folds: list[int | None],
    out: Path,
    answers: dict[str, Path],
    crops: Path,
) -> dict:
    if answers and len(folds) > 1:
        raise SystemExit("answers belong to the crops of one fold")
    places, visible = tables(roles)
    halves = []
    for fold in folds:
        found = methods(places, seeds, fold, out / f"fold{fold}" if fold is not None else out)
        halves.append(both_sets(places, visible, found))
    record = {
        "roles": roles,
        "seeds": seeds,
        "label_commit": scoring.LABEL_COMMIT,
        "images": left_out(roles),
        "before": average(halves) if len(halves) > 1 else halves[0],
    }
    if answers:
        record |= judgement(places, visible, found, crops, answers)
    return record


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs=3, required=True, help="run names, as in finds_*")
    parser.add_argument("--role", nargs="+", default=[TEST])
    parser.add_argument("--exam", action="store_true", help="needed for role test")
    parser.add_argument("--fold", type=int, nargs="+", help="halves to average, not for test")
    parser.add_argument("--out", type=Path, default=CACHE / "exam" / "dry")
    parser.add_argument("--crops", type=Path, help="folder of cloud.py::crops")
    parser.add_argument("--answers", nargs=2, metavar="NAME=CSV", default=[])
    options = parser.parse_args(arguments)
    guard(options.role, options.exam)
    test = TEST in options.role
    answers = dict(entry.split("=", 1) for entry in options.answers)
    if test and (len(answers) != 2 or options.fold):
        parser.error("role test takes the answers of two readers and no --fold")
    out = CACHE / "exam" / TEST if test else options.out
    record = result(
        options.role,
        options.seeds,
        options.fold or [None],
        out,
        {name: Path(path) for name, path in answers.items()},
        options.crops or out / "crops",
    )
    target = RESULT if test else out / "result.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
