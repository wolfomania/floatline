"""Score every run on the benchmarks and write EXPERIMENTS.md from the saved records."""

import argparse
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import Window
from scipy.spatial import cKDTree

from tanks import compare, dataset, pictures, score
from tanks.render import PIXEL

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "experiments"
DOCS = ROOT / "docs"
PAGE = DOCS / "experiments.md"
EXAMPLES = RECORDS / "examples.csv"
ROOF = RECORDS / "roof_type" / "results.json"
ROOF_RATE = "3%"
LABEL_COMMIT = "acef542"
LABEL_VERSION = 2
OLD_COMMIT = "d4f0ff5"
OLD_VERSION = 1
BUDGETS = compare.BUDGETS
SIZE_BUDGET = 100
FIXED_SCORE = 0.5
MIN_SCORE = 0.1
SIZES = {"20-30 m": (20, 30), "30-50 m": (30, 50), "over 50 m": (50, np.inf)}
PORTS = {"tianjin": "tune", "rotterdam": "check"}
BOXES = ["left", "top", "right", "bottom"]
CURVE_BUDGETS = [int(b) for b in np.unique(np.round(np.geomspace(5, 200, 25)))]
WINDOW_M = 1000
STEP_M = 100
CROP_PIXELS = 800
EXAMPLE_BUDGET = 100
EXAMPLE_RUN = "iceye_umbra_more_labels"
MODAL_GPU = "NVIDIA A10G (Modal)"
MODAL_SETTINGS = {"precision": "bf16", "workers": 6}
AUGMENTATIONS = {
    "HorizontalFlip": "flip",
    "RandomBrightnessContrast": "brightness",
    "GaussianBlur": "blur",
    "GaussNoise": "noise",
    "AdditiveNoise": "speckle",
    "Affine": "scale",
}


def apart(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    row, col, radius = dataset.base(boxes)
    tree = cKDTree(np.column_stack([row, col]))
    alive = np.zeros(len(row), bool)
    reach = dataset.CLOSEST * 2 * radius.max(initial=0)
    for index in np.argsort(-scores, kind="stable"):
        near = [n for n in tree.query_ball_point([row[index], col[index]], reach) if alive[n]]
        gap = np.hypot(row[near] - row[index], col[near] - col[index])
        alive[index] = (gap >= dataset.CLOSEST * (radius[near] + radius[index])).all()
    return np.flatnonzero(alive)


def load_finds(path: Path) -> pd.DataFrame:
    finds = pd.read_csv(path)
    finds = finds[finds["score"] >= MIN_SCORE]
    if not set(BOXES) <= set(finds):
        return finds
    kept = [
        image.iloc[apart(image[BOXES].to_numpy(float), image["score"].to_numpy(float))]
        for _, image in finds.groupby("scene")
    ]
    finds = pd.concat(kept, ignore_index=True)
    row, col, radius = dataset.base(finds[BOXES].to_numpy(float))
    return finds.assign(row=row, col=col, radius=radius)


def pairs(tanks: pd.DataFrame, finds: pd.DataFrame) -> np.ndarray:
    places = tanks[["row", "col"]].to_numpy(float)
    reach = tanks["radius"].to_numpy(float)
    taken = np.full(len(tanks), -1)
    if not len(tanks):
        return taken
    spots = finds[["row", "col"]].to_numpy(float)
    for index in np.argsort(-finds["score"].to_numpy(float), kind="stable"):
        gap = np.hypot(*(places - spots[index]).T) / reach
        free = np.where(taken < 0, gap, np.inf)
        nearest = int(np.argmin(free))
        if free[nearest] <= 1:
            taken[nearest] = index
    return taken


def average_precision(hits: np.ndarray, wrong: np.ndarray) -> float:
    seen = hits[~np.isnan(hits)]
    scores = np.concatenate([seen, wrong])
    right = np.concatenate([np.ones(len(seen)), np.zeros(len(wrong))])
    right = right[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    return float((best_after * right).sum() / len(hits))


def at_score(hits: np.ndarray, wrong: np.ndarray, limit: float) -> tuple[float | None, float]:
    found = int((hits >= limit).sum())
    boxes = found + int((wrong >= limit).sum())
    return (found / boxes if boxes else None), found / len(hits)


def percent(share: float | None) -> float | None:
    return None if share is None else round(100 * float(share), 1)


def by_size(diameters: np.ndarray, seen: np.ndarray) -> dict:
    groups = {}
    for name, (low, high) in SIZES.items():
        inside = (diameters >= low) & (diameters < high)
        share = percent(seen[inside].mean()) if inside.any() else None
        groups[name] = {"tanks": int(inside.sum()), "found": share}
    return groups


def pool(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame) -> compare.Port:
    graded = score.grade(places, visible, finds)
    hits, wrong = (np.concatenate(graded[name].tolist()) for name in ("hits", "wrong"))
    return compare.Port(hits, wrong, float(graded["area_km2"].sum()))


def precision_curve(hits: np.ndarray, wrong: np.ndarray) -> list[float | None]:
    seen = hits[~np.isnan(hits)]
    scores = np.concatenate([seen, wrong])
    right = np.concatenate([np.ones(len(seen)), np.zeros(len(wrong))])
    right = right[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    recall = 100 * np.cumsum(right) / len(hits)
    places = np.searchsorted(recall, np.arange(1, 101))
    return [percent(best_after[i]) if i < len(right) else None for i in places]


def curves(port: compare.Port) -> dict:
    shares = score.curve(port.hits, port.wrong, port.area_km2, CURVE_BUDGETS)
    return {
        "found_curve": [percent(share) for share in shares],
        "precision_curve": precision_curve(port.hits, port.wrong),
    }


def port_scores(port: compare.Port, scored: bool) -> dict:
    values = compare.shares([port])
    result = {"tanks": len(port.hits), "area_km2": round(port.area_km2, 2)}
    result |= {f"found_{budget}": percent(values[i]) for i, budget in enumerate(BUDGETS)}
    result["found_20_100"] = percent(values[-1])
    result["average_precision"] = percent(average_precision(port.hits, port.wrong))
    precision, recall = at_score(port.hits, port.wrong, FIXED_SCORE)
    result["precision_at_score"] = percent(precision) if scored else None
    result["recall_at_score"] = percent(recall) if scored else None
    return result


def matched(places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame, limit: float):
    rows = []
    for scene in places["scene"]:
        tanks = visible[visible["scene"] == scene]
        found = finds[finds["scene"] == scene].reset_index(drop=True)
        for tank, index in zip(tanks.itertuples(), pairs(tanks, found), strict=True):
            if not tank.counts:
                continue
            row = {"diameter": 2 * tank.radius * PIXEL, "seen": False}
            if index >= 0 and found["score"][index] > limit:
                find = found.iloc[index]
                row["seen"] = True
                row["centre"] = np.hypot(find.row - tank.row, find.col - tank.col) * PIXEL
                row["width"] = abs(find.radius - tank.radius) * 2 * PIXEL
            rows.append(row)
    return pd.DataFrame(rows, columns=["diameter", "seen", "centre", "width"])


def development_scores(places, visible, finds: dict, scored: bool) -> dict:
    chosen = {port: places[places["role"] == role] for port, role in PORTS.items()}
    ports = {port: pool(chosen[port], visible, finds[port]) for port in PORTS}
    wrong = np.concatenate([port.wrong for port in ports.values()])
    limit = score.cut_off(wrong, sum(port.area_km2 for port in ports.values()), SIZE_BUDGET)
    tanks = pd.concat([matched(chosen[port], visible, finds[port], limit) for port in PORTS])
    seen = tanks["seen"].to_numpy(bool)
    return {
        "label_commit": LABEL_COMMIT,
        "ports": {
            port: {
                "images": len(chosen[port]),
                **port_scores(ports[port], scored),
                **curves(ports[port]),
            }
            for port in PORTS
        },
        "by_diameter": by_size(tanks["diameter"].to_numpy(), seen),
        "box_position": {
            "matched_tanks": int(seen.sum()),
            "median_centre_distance_m": round(float(tanks["centre"].median()), 2),
            "median_diameter_error_m": round(float(tanks["width"].median()), 2),
        },
    }


def training_scores(
    places: pd.DataFrame, visible: pd.DataFrame, finds: pd.DataFrame, misplaced: list[str]
) -> dict:
    chosen = places[places["scene"].isin(finds["scene"])]
    wrong_labels = chosen["scene"].isin(misplaced)
    iceye = chosen["scene"].str.startswith("ICEYE")
    groups = {
        "ICEYE": chosen[iceye & ~wrong_labels],
        "ICEYE, misplaced labels": chosen[iceye & wrong_labels],
        "Umbra": chosen[~iceye],
    }
    result = {}
    for name, images in groups.items():
        if len(images):
            port = pool(images, visible, finds[finds["scene"].isin(images["scene"])])
            result[name] = {"images": len(images), **port_scores(port, scored=True)}
    return result


def best_window(tanks: pd.DataFrame, size: int, step: int) -> tuple[int, str, int, int]:
    best = (0, "", 0, 0)
    for scene, inside in tanks[tanks["counts"]].groupby("scene"):
        rows, cols = inside["row"].to_numpy(), inside["col"].to_numpy()
        for top in range(0, int(rows.max()) + 1, step):
            band = cols[(rows >= top) & (rows < top + size)]
            for left in range(0, int(cols.max()) + 1, step):
                count = int(((band >= left) & (band < left + size)).sum())
                if count > best[0]:
                    best = (count, scene, top, left)
    return best


def judged(tanks: pd.DataFrame, finds: pd.DataFrame, limit: float) -> pd.DataFrame:
    finds = finds[finds["score"] > limit].reset_index(drop=True)
    taken = pairs(tanks, finds)
    counted = tanks["counts"].to_numpy(bool)
    hit = finds.loc[taken[counted & (taken >= 0)], BOXES].assign(kind="found")
    extra = finds.loc[taken[~counted & (taken >= 0)], BOXES].assign(kind="found, not counted")
    false = finds.drop(index=taken[taken >= 0])[BOXES].assign(kind="wrong")
    lost = tanks[counted & (taken < 0)]
    lost = pd.DataFrame(
        {
            "left": lost["col"] - lost["radius"],
            "top": lost["row"] - lost["radius"],
            "right": lost["col"] + lost["radius"],
            "bottom": lost["row"] + lost["radius"],
            "kind": "missed",
        }
    )
    return pd.concat([hit, extra, lost, false], ignore_index=True)


def cut_crop(source: Path, top: int, left: int, size: int, target: Path):
    with rasterio.open(source) as image:
        pixels = image.read(1, window=Window(left, top, size, size))
    crop = Image.fromarray(pixels).resize((CROP_PIXELS, CROP_PIXELS), Image.Resampling.BOX)
    crop.save(target, quality=85)


def example_boxes(places, visible, record: dict, scenes: Path) -> pd.DataFrame:
    name = record["volume_name"]
    size, step = round(WINDOW_M / PIXEL), round(STEP_M / PIXEL)
    tables = []
    for port, role in PORTS.items():
        chosen = places[places["role"] == role]
        finds = load_finds(ROOT / "cache" / f"finds_{name}_{role}.csv")
        limit = score.threshold(score.grade(chosen, visible, finds), EXAMPLE_BUDGET)
        _, scene, top, left = best_window(
            visible[visible["scene"].isin(chosen["scene"])], size, step
        )
        boxes = judged(visible[visible["scene"] == scene], finds[finds["scene"] == scene], limit)
        boxes[BOXES] -= [left, top, left, top]
        boxes[BOXES] *= CROP_PIXELS / size
        inside = (boxes["right"] > 0) & (boxes["left"] < CROP_PIXELS)
        inside &= (boxes["bottom"] > 0) & (boxes["top"] < CROP_PIXELS)
        cut_crop(scenes / f"{scene}.tif", top, left, size, DOCS / f"crop_{port}.jpg")
        tables.append(boxes[inside].round(1).assign(port=port, scene=scene, run=record["run"]))
    return pd.concat(tables, ignore_index=True)


def committed(path: str, commit: str) -> pd.DataFrame:
    command = ["git", "-C", str(ROOT), "show", f"{commit}:{path}"]
    return pd.read_csv(io.StringIO(subprocess.check_output(command, text=True)))


def dump(record: dict) -> str:
    text = json.dumps(record, indent=2)
    numbers = r"\[\s*((?:(?:-?[\d.]+|null),\s*)+(?:-?[\d.]+|null))\s*\]"
    return re.sub(numbers, lambda m: f"[{' '.join(m[1].split())}]", text) + "\n"


def labelled(commit: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return committed("data/places.csv", commit), committed("data/visible.csv", commit)


def previous_scores(places, visible, finds: dict) -> dict:
    ports = {}
    for port, role in PORTS.items():
        chosen = places[places["role"] == role]
        values = compare.shares([pool(chosen, visible, finds[port])])
        ports[port] = {"images": len(chosen), "found_20_100": percent(values[-1])}
    return {"label_commit": OLD_COMMIT, "ports": ports}


def score_records(scenes: Path):
    places, visible = labelled(LABEL_COMMIT)
    old = labelled(OLD_COMMIT)
    example = None
    for record in read_records():
        name = record.get("volume_name", "simple" if not record["satellites"] else record["run"])
        paths = {port: ROOT / "cache" / f"finds_{name}_{role}.csv" for port, role in PORTS.items()}
        if not all(path.exists() for path in paths.values()):
            print(record["run"], "has no finds in cache/")
            continue
        finds = {port: load_finds(path) for port, path in paths.items()}
        scored = bool(record["satellites"])
        record["scores"] = development_scores(places, visible, finds, scored)
        record["scores"]["previous"] = previous_scores(*old, finds)
        train = ROOT / "cache" / f"finds_{name}_train.csv"
        if train.exists():
            misplaced = record.get("misplaced_images", [])
            record["scores"]["training_ports"] = training_scores(
                places, visible, load_finds(train), misplaced
            )
        path = RECORDS / f"{record['run'].replace(' ', '_')}.json"
        path.write_text(dump(record))
        example = record if record["run"] == EXAMPLE_RUN else example
        print(record["run"])
    if example and scenes.is_dir():
        DOCS.mkdir(exist_ok=True)
        example_boxes(places, visible, example, scenes).to_csv(EXAMPLES, index=False)


def read_records() -> list[dict]:
    records = [json.loads(path.read_text()) for path in RECORDS.glob("*.json")]
    return sorted(
        records, key=lambda r: (r.get("order", np.inf), r.get("started_utc", ""), r["run"])
    )


def history(record: dict) -> pd.DataFrame | None:
    if "history" in record:
        return pd.DataFrame(record["history"])
    path = ROOT / "results" / "training" / f"{record['run']}.csv"
    return pd.read_csv(path) if path.exists() else None


def show(value) -> str:
    return "-" if value is None or value == "" else str(value)


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *[[show(cell) for cell in row] for row in rows]]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def rate(value: float | None) -> str | None:
    return None if value is None else np.format_float_scientific(value, trim="-", exp_digits=1)


def augmentation(settings: dict | None) -> str | None:
    if settings is None:
        return None
    parts = []
    for name, options in settings.items():
        span = " " + "-".join(map(str, options["scale"])) if "scale" in options else ""
        parts.append(f"{AUGMENTATIONS.get(name, name)}{span} ({options.get('p')})")
    return ", ".join(parts)


def setting(key: str):
    return lambda record: record.get("settings", {}).get(key)


def encoder_ratio(record: dict) -> float | None:
    low, high = (setting(key)(record) for key in ("learning_rate", "encoder_learning_rate"))
    return round(high / low, 2) if low and high else None


def hardware(key: str):
    def read(record: dict):
        known = MODAL_SETTINGS[key] if record.get("gpu") == MODAL_GPU else None
        return record.get("settings", {}).get(key, known)

    return read


def phrase(text: str, default=None):
    return lambda value: "" if value == default else text.format(value)


SHARED = [
    ("model", lambda r: r.get("model"), phrase("{}")),
    ("pretrained weights", lambda r: r.get("pretrained_weights"), phrase("pretrained {}")),
    ("resolution", setting("resolution"), phrase("{} px")),
    ("batch size", setting("batch_size"), phrase("batch {}")),
    ("gradient accumulation", setting("gradient_accumulation"), phrase("accumulation {}", 1)),
    ("optimizer", setting("optimizer"), phrase("optimizer {}")),
    ("encoder rate ratio", encoder_ratio, phrase("encoder rate {} times the learning rate")),
    ("weight decay", setting("weight_decay"), phrase("weight decay {}")),
    ("EMA decay", setting("ema_decay"), phrase("EMA decay {}")),
    ("multi-scale", setting("multi_scale"), phrase("multi-scale {}", "off")),
    ("scale jitter", setting("scale_jitter"), phrase("scale jitter {}", False)),
    ("frozen encoder", setting("freeze_encoder"), phrase("frozen encoder {}", False)),
    ("share of empty tiles", setting("empty_share"), phrase("share of empty tiles {}")),
    ("held-out half", lambda r: r.get("fold"), phrase("held-out half {}")),
    ("GPU", lambda r: r.get("gpu"), phrase("{}")),
    ("mixed precision", hardware("precision"), phrase("{} mixed precision")),
    ("data workers", hardware("workers"), phrase("{} data workers")),
    ("Python", lambda r: r.get("software", {}).get("python"), phrase("Python {}")),
    ("rfdetr", lambda r: r.get("software", {}).get("rfdetr"), phrase("rfdetr {}")),
]


def labels(record: dict) -> str | None:
    source = record.get("label_source")
    if not source:
        return None
    return "map + missing tanks" if "unmapped" in source else "map"


COLUMNS = [
    ("satellites", lambda r: ", ".join(r["satellites"])),
    ("images", lambda r: r.get("training_images")),
    ("tiles", lambda r: r.get("tiles")),
    ("boxes", lambda r: r.get("boxes")),
    ("labels", labels),
    ("learning rate", lambda r: rate(setting("learning_rate")(r))),
    ("augmentation (p)", lambda r: augmentation(setting("augmentation")(r))),
    ("epoch limit", setting("epoch_limit")),
    ("patience", setting("early_stopping_patience")),
    ("minutes", lambda r: r.get("training_minutes")),
]


def listed(values: list) -> str | None:
    known = dict.fromkeys(str(value) for value in values if value is not None)
    return ", ".join(known) or None


def minutes(values: list) -> str | None:
    known = [value for value in values if value is not None]
    if not known:
        return None
    return str(known[0]) if len(set(known)) == 1 else f"{min(known)}-{max(known)}"


def configuration(records: list[dict]) -> list[str]:
    trained = [record for record in records if record["satellites"]]
    columns, common = list(COLUMNS), []
    versions = {record.get("label_version") for record in trained}
    if len(versions) > 1:
        columns.insert(4, ("labels version", lambda r: r.get("label_version")))
    for name, read, text in SHARED:
        values = [read(record) for record in trained]
        if any(value != values[0] for value in values):
            columns.append((name, read))
        elif values[0] is not None and text(values[0]):
            common.append(text(values[0]))
    rows, several = [], False
    for name, members in pictures.groups(trained):
        cells = [name, listed([setting("seed")(m) for m in members])]
        for title, read in columns:
            values = [read(member) for member in members]
            cells.append(minutes(values) if title == "minutes" else listed(values))
            several |= title != "minutes" and len(set(map(str, values))) > 1
        rows.append(cells)
    parts = [f"All trained runs: {', '.join(common)}. The ring search has no training."]
    if several:
        parts.append("A cell with several values lists them in run order, seed 0 first.")
    parts.append(table(["run", "seeds", *[name for name, _ in columns]], rows))
    missing = {}
    for record in trained:
        for image in record.get("images_without_tile_count", []):
            missing.setdefault(image, []).append(record["run"])
    for image, runs in missing.items():
        parts.append(
            f"Tiles and boxes of seed 0 of {', '.join(runs)} do not count the {image} image."
        )
    return parts


def trained_on(records: list[dict]) -> str:
    scored = f"labels version {LABEL_VERSION} (commit {LABEL_COMMIT}, 28 December 2026)"
    versions = {r.get("label_version") for r in records if r["satellites"]}
    if versions == {OLD_VERSION}:
        return f"Runs were trained with labels version {OLD_VERSION} and are scored with {scored}."
    return f"Runs are scored with {scored}."


def port_cells(record: dict, port: str, keys: list[str]) -> list:
    part = record.get("scores", {}).get("ports", {}).get(port, {})
    return [part.get(key) for key in keys]


def mean(values: list, digits: int = 1) -> str | None:
    known = [value for value in values if value is not None]
    return f"{np.mean(known):.{digits}f}" if known else None


def spread(values: list, digits: int = 1) -> str | None:
    known = [value for value in values if value is not None]
    if len(known) < 2:
        return mean(known, digits)
    return f"{mean(known, digits)} ({min(known):.{digits}f}-{max(known):.{digits}f})"


def results(records: list[dict]) -> list[str]:
    keys = [*[f"found_{budget}" for budget in BUDGETS], "found_20_100"]
    keys += ["average_precision", "precision_at_score", "recall_at_score"]
    header = ["run", "seeds", *[f"found {budget}" for budget in BUDGETS], "found 20-100", "AP"]
    header += [f"precision {FIXED_SCORE}", f"recall {FIXED_SCORE}"]
    shown = pictures.groups(records)
    parts = []
    for port in PORTS:
        tanks, area = port_cells(records[0], port, ["tanks", "area_km2"])
        rows = []
        for name, members in shown:
            values = zip(*[port_cells(m, port, keys) for m in members], strict=True)
            count = len(members) if members[0]["satellites"] else None
            rows.append([name, count, *[spread(list(column)) for column in values]])
        parts.append(f"### {port.title()}: {tanks} tanks, {area} km²")
        parts.append(table(header, rows))
    return parts


def label_change(records: list[dict]) -> list[str]:
    scored = [r for r in records if "previous" in r.get("scores", {})]
    if not scored:
        return []
    header = ["run"]
    for port in PORTS:
        header += [f"{port.title()}, version {v}" for v in (OLD_VERSION, LABEL_VERSION)]
    rows = []
    for name, members in pictures.groups(scored):
        row = [name]
        for port in PORTS:
            for part in ("previous", None):
                scores = [m["scores"][part] if part else m["scores"] for m in members]
                row.append(mean([s["ports"][port]["found_20_100"] for s in scores]))
        rows.append(row)
    first = scored[0]["scores"]
    images = [first["previous"]["ports"]["rotterdam"]["images"]]
    images.append(first["ports"]["rotterdam"]["images"])
    lead = (
        f"Found 20-100, mean over seeds. Version {OLD_VERSION} is commit {OLD_COMMIT} with "
        f"{images[0]} Rotterdam images, version {LABEL_VERSION} is commit {LABEL_COMMIT} with "
        f"{images[1]} (Maassluis left out)."
    )
    return [f"### Labels version {OLD_VERSION} and {LABEL_VERSION}", lead, table(header, rows)]


def held_out(records: list[dict]) -> list[str]:
    keys = [*[f"found_{budget}" for budget in BUDGETS], "found_20_100"]
    rows = []
    for name, members in pictures.groups(records):
        parts = [m for m in members if m.get("held_out")]
        if not parts:
            continue
        halves = ", ".join(str(m["held_out"].get("fold", m.get("fold"))) for m in parts)
        cells = [spread([m["held_out"].get(key) for m in parts]) for key in keys]
        rows.append([name, halves, *cells])
    if not rows:
        return []
    header = ["run", "held-out halves", *[f"found {budget}" for budget in BUDGETS], "found 20-100"]
    lead = "Scored on the half of the training ports left out of training, mean and range."
    return ["### Held-out training ports", lead, table(header, rows)]


def sizes(records: list[dict]) -> str:
    first = records[0]["scores"]["by_diameter"]
    header = ["run", *[f"{name} ({first[name]['tanks']} tanks)" for name in SIZES]]
    header += ["centre distance, m", "diameter error, m"]
    keys = ["median_centre_distance_m", "median_diameter_error_m"]
    rows = []
    for name, members in pictures.groups(records):
        scores = [m.get("scores", {}) for m in members]
        groups = [s.get("by_diameter", {}) for s in scores]
        row = [name, *[mean([g.get(size, {}).get("found") for g in groups]) for size in SIZES]]
        trained = members[0]["satellites"]
        positions = [s.get("box_position", {}) if trained else {} for s in scores]
        rows.append([*row, *[mean([p.get(key) for p in positions], 2) for key in keys]])
    return table(header, rows)


def validation_note(records: list[dict]) -> list[str]:
    checked = [r for r in records if labels(r) and "validation" in r]
    mixed = len({r.get("label_version") for r in checked}) > 1
    versions = {}
    for record in checked:
        name = labels(record) + (f" (version {record.get('label_version')})" if mixed else "")
        versions[name] = record["validation"]["boxes"]
    if len(set(versions.values())) < 2:
        return []
    listed = ", ".join(f"{name} {boxes}" for name, boxes in versions.items())
    return [f"Validation boxes differ between the training labels: {listed}."]


def training(records: list[dict]) -> str:
    header = ["run", "loss first", "loss last", "best epoch / epochs run"]
    header += ["mAP50-95 at best", "mAP50-95 last"]
    rows = []
    for name, members in pictures.groups(records):
        runs = [history(m) for m in members if m["satellites"]]
        runs = [epochs for epochs in runs if epochs is not None]
        if not runs:
            continue
        best = [int(epochs["map_50_95"].to_numpy().argmax()) for epochs in runs]
        loss = [mean([e["train_loss"].iloc[i] for e in runs]) for i in (0, -1)]
        counts = ", ".join(f"{b + 1}/{len(e)}" for b, e in zip(best, runs, strict=True))
        top = [e["map_50_95"].iloc[b] for b, e in zip(best, runs, strict=True)]
        last = [e["map_50_95"].iloc[-1] for e in runs]
        rows.append([name, *loss, counts, spread(top, 2), spread(last, 2)])
    return table(header, rows)


def training_ports(records: list[dict]) -> list[str]:
    header = ["run", "images of", "images", "tanks", "found 100", "AP"]
    header += [f"precision {FIXED_SCORE}", f"recall {FIXED_SCORE}"]
    keys = ["images", "tanks", "found_100", "average_precision"]
    keys += ["precision_at_score", "recall_at_score"]
    rows, notes = [], []
    for record in records:
        parts = record.get("scores", {}).get("training_ports")
        if not parts:
            continue
        for satellite, part in parts.items():
            label = pictures.GROUPS[satellite]
            rows.append([record["run"], label, *[part[key] for key in keys]])
        rows += [[record["run"], port.title(), *port_cells(record, port, keys)] for port in PORTS]
        if record.get("note"):
            notes.append(f"{record['run']}: {record['note']}")
    if not rows:
        return []
    lead = "Training ports are the training images with saved boxes for the run, one seed."
    return [" ".join([lead, *notes]), table(header, rows)]


BENCHMARKS = [
    (
        "tank",
        f"mapped tank at least {dataset.COUNTED:g} m wide; boxes on other listed tanks count "
        "neither as found nor as wrong, as do tanks that both readers of the label check reject",
    ),
    (
        "found 20, 50, 100, 20-100",
        "% of tanks found with that many wrong boxes per 100 km²; 20-100 is the mean",
    ),
    ("AP", f"average precision over the full images, scores from {MIN_SCORE}"),
    (
        f"precision, recall {FIXED_SCORE}",
        f"boxes with a score from {FIXED_SCORE}; none for the ring search, on another scale",
    ),
    (
        "diameter groups",
        f"% found at {SIZE_BUDGET} wrong boxes per 100 km², both ports pooled, lower bound "
        "included",
    ),
    ("centre distance, diameter error", "median of found against mapped at the same cut-off"),
    (
        "loss, mAP50-95",
        "training loss per epoch from 1; validation on Tianjin tiles, EMA weights; best epoch by "
        "mAP50-95",
    ),
    ("minutes", "first to last line of the training log"),
]


def picture(name: str, caption: str) -> str:
    return f"![{name.replace('_', ' ')}]({name}.png)\n{caption}"


def seen_pictures(records: list[dict]) -> list[str]:
    runs = [r["run"] for r in records if r.get("scores", {}).get("training_ports")]
    if not runs:
        return []
    caption = (
        f"Seed 0 of {runs[0]}: training ports in colour, development ports in grey, images in "
        "brackets, each group at its own cut-off."
    )
    return [picture("seen_unseen", caption)]


def example_pictures() -> list[str]:
    if not EXAMPLES.exists():
        return []
    parts = ["## Examples"]
    for port, rows in pd.read_csv(EXAMPLES).groupby("port", sort=False):
        day = re.search(r"_(\d{4})(\d\d)(\d\d)T", rows["scene"].iloc[0]).groups()
        caption = (
            f"{rows['run'].iloc[0]} at {EXAMPLE_BUDGET} wrong boxes per 100 km², the "
            f"{WINDOW_M / 1000:g} km window with the most mapped tanks ({STEP_M} m steps, first "
            f"on a tie), image of {'-'.join(day)}: ICEYE Open Data, CC BY 4.0; tank outlines © "
            "OpenStreetMap contributors. Not counted: tanks missing from the map or rejected by "
            f"the label check, under {dataset.COUNTED:g} m wide or for water."
        )
        parts.append(picture(f"examples_{port}", caption))
    return parts


def read_roof() -> dict | None:
    return json.loads(ROOF.read_text()) if ROOF.exists() else None


def roof_section(roof: dict | None) -> list[str]:
    if roof is None:
        return []
    header = ["model", f"Botlek recognised at {ROOF_RATE}", "Europoort recognised"]
    header += ["Europoort fixed roofs wrong", "Europoort AUC"]
    rows = []
    for model in [m for m in roof["models"] if "europoort" in m]:
        check = model["europoort"][ROOF_RATE]
        row = [model["name"], model["botlek"][ROOF_RATE]["recall"], check["recall"]]
        rows.append([*row, check["wrong"], f"{model['europoort_auc']['value']:.2f}"])
    train, other = roof["training_data"], roof["check_data"]
    data = (
        f"{train['area']}: {train['tanks']} tanks ({train['floating_tanks']} floating), "
        f"{train['readings']:,} readings, {train['images']} {train['satellite']} images, "
        f"cross-validated; {other['area']}: {other['tanks']} tanks "
        f"({other['floating_tanks']} floating), {other['readings']} readings, "
        f"{other['images']} {other['satellite']} images; floating is an open roof in the AHN4 or "
        "AHN6 laser survey; the Europoort share of the rule was known before the check, and no "
        "model output was."
    )
    caption = (
        "Shares are in % of readings, lines are 95% intervals over tanks, and Europoort uses "
        f"the thresholds of {ROOF_RATE} wrong on Botlek."
    )
    return ["## Roof type", picture("roof_type", caption), table(header, rows), data]


def render(records: list[dict]) -> str:
    sections = [
        "# Experiments",
        f"{trained_on(records)} A row is one recipe: the mean over its seeds, with the range in "
        "brackets. Single runs are in ../experiments/*.json and are the thin lines and dots in "
        "the charts.",
        "## Results",
        picture("found", "Share of mapped tanks found against allowed wrong boxes, log scale."),
        *results(records),
        *held_out(records),
        *label_change(records),
        picture(
            "precision_recall",
            "Best precision at that recall or higher, over the full development images.",
        ),
        "### By tank diameter and box position",
        picture(
            "by_diameter",
            f"Share found at {SIZE_BUDGET} wrong boxes per 100 km², Tianjin and Rotterdam pooled.",
        ),
        sizes(records),
        "## Configuration",
        *configuration(records),
        "## Training",
        picture("training", "Loss and validation mAP50-95 per epoch; the dot is the best epoch."),
        *([" ".join(validation_note(records))] if validation_note(records) else []),
        training(records),
        *seen_pictures(records),
        *training_ports(records),
        *example_pictures(),
        *roof_section(read_roof()),
        "## Benchmarks",
        table(["name", "definition"], [list(row) for row in BENCHMARKS]),
    ]
    page = "\n\n".join(sections) + "\n"
    return re.sub(r"^(##.*)\n\n", r"\1\n", page, flags=re.MULTILINE)


def draw(records: list[dict]):
    DOCS.mkdir(exist_ok=True)
    trained = [r for r in records if r["satellites"]]
    histories = {r["run"]: history(r) for r in trained}
    histories = {run: epochs for run, epochs in histories.items() if epochs is not None}
    pictures.training(records, histories, DOCS / "training.png")
    pictures.found(records, CURVE_BUDGETS, DOCS / "found.png")
    pictures.precision_recall(records, DOCS / "precision_recall.png")
    pictures.by_diameter(records, DOCS / "by_diameter.png")
    paint = pictures.colours(records)
    for name, members in pictures.groups(records):
        members = [m for m in members if m.get("scores", {}).get("training_ports")]
        if members:
            colour = paint[members[0]["run"]]
            pictures.seen_unseen(members, name, colour, DOCS / "seen_unseen.png")
            break
    roof = read_roof()
    if roof:
        pictures.roof_type(roof, ROOF_RATE, DOCS / "roof_type.png")
    if EXAMPLES.exists():
        for port, rows in pd.read_csv(EXAMPLES).groupby("port", sort=False):
            title = f"Found, missed and wrong boxes, {port.title()}"
            crop = DOCS / f"crop_{port}.jpg"
            pictures.examples(crop, rows, title, DOCS / f"examples_{port}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="score the runs again from cache/")
    parser.add_argument(
        "--scenes", type=Path, default=ROOT / "cache" / "scenes", help="redrawn images, for --score"
    )
    options = parser.parse_args()
    if options.score:
        score_records(options.scenes)
    records = read_records()
    DOCS.mkdir(exist_ok=True)
    draw(records)
    PAGE.write_text(render(records))


if __name__ == "__main__":
    main()
