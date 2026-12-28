"""Add the tanks that two blind readers find among the unmatched boxes of the training images."""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tanks import dataset, exam
from tanks.frame import Frame
from tanks.rings import Placement
from tanks.tiles import TILE, area, clip

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ("mean3", "mean3_ibm")
HALVES = (0, 1)
BUDGET = 50
CONTROL_SHARE = 0.12
MAYBE_TANK = 0.3
SIDES = ["left", "top", "right", "bottom"]
SEED = 20261228
OVERSIZED = 100.0
VIEWS = 3


def tables(data: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    places = pd.read_csv(data / "places.csv")
    chosen = (places["role"] == "train") & places["scene"].str.startswith("ICEYE")
    places = places[chosen].reset_index(drop=True)
    visible = pd.read_csv(data / "visible.csv")
    return places, visible[visible["scene"].isin(places["scene"])].reset_index(drop=True)


def proposals(cache: Path) -> dict[str, pd.DataFrame]:
    """The held-out boxes of each run, both halves joined."""
    found = {}
    for run in RUNS:
        parts = [dataset.read_finds(cache / f"finds_{run}_fold{h}_train.csv") for h in HALVES]
        found[run] = pd.concat(parts, ignore_index=True)
    return found


def pool(places: pd.DataFrame, visible: pd.DataFrame, found: dict) -> pd.DataFrame:
    """Unmatched boxes of all runs, with their sides, port and the runs of their group."""
    boxes = exam.pool(places, visible, found, BUDGET)
    for name in SIDES:
        boxes[name] = [
            found[run].at[i, name] for run, i in zip(boxes["method"], boxes["find"], strict=True)
        ]
    runs = boxes.groupby("group")["method"].agg(lambda names: "+".join(sorted(set(names))))
    ports = places.set_index("scene")["port"]
    return boxes.assign(runs=boxes["group"].map(runs), port=boxes["scene"].map(ports))


def best(pooled: pd.DataFrame) -> pd.DataFrame:
    """One box per group, the one with the highest score."""
    ordered = pooled.sort_values("score", ascending=False, kind="stable")
    return ordered.drop_duplicates("group").sort_values("group").reset_index(drop=True)


def spread(crops: pd.DataFrame, count: int, offset: float) -> pd.DataFrame:
    """Every n-th crop by port and size, so that a sample has the same mix."""
    ordered = crops.sort_values(["port", "radius", "group"])
    picks = ((np.arange(count) + offset) * len(ordered) / count).astype(int)
    return ordered.iloc[picks]


def known_tanks(counted: pd.DataFrame, wanted: pd.DataFrame) -> pd.DataFrame:
    """For each wanted box the unused counted tank of its port nearest in size."""
    free = np.ones(len(counted), bool)
    radius, port = counted["radius"].to_numpy(float), counted["port"].to_numpy()
    picks = []
    for box in wanted.itertuples():
        near = free & (port == box.port)
        near = near if near.any() else free
        if not near.any():
            break
        gap = np.where(near, np.abs(radius - box.radius), np.inf)
        picks.append(int(np.argmin(gap)))
        free[picks[-1]] = False
    return counted.iloc[picks]


def plan(places: pd.DataFrame, visible: pd.DataFrame, pooled: pd.DataFrame, found: dict) -> list:
    """Crop jobs per image: the pooled boxes, known tanks and the sizes of the empty places."""
    crops = best(pooled)
    wanted = round(CONTROL_SHARE / (1 - 2 * CONTROL_SHARE) * len(crops))
    counted = visible[visible["counts"].astype(bool)]
    counted = counted.assign(port=counted["scene"].map(places.set_index("scene")["port"]))
    counted = counted.sample(frac=1, random_state=SEED).reset_index(drop=True)
    tanks = known_tanks(counted, spread(crops, wanted, 0.25))
    empties = spread(crops, wanted, 0.75)
    columns = ["scene", "row", "col", "radius", "group"]
    items = pd.concat(
        [crops[columns].assign(kind="box"), tanks[columns[:-1]].assign(kind="tank", group=-1)]
    )
    maybe = pd.concat(found.values(), ignore_index=True)
    maybe = pd.concat([maybe[maybe["score"] >= MAYBE_TANK], pooled]).assign(counts=False)
    fields = ["row", "col", "radius", "counts"]
    jobs = []
    for index, scene in enumerate(places["scene"].sort_values()):
        known = [part.loc[part["scene"] == scene, fields] for part in (visible, maybe)]
        jobs.append(
            {
                "scene": scene,
                "items": items[items["scene"] == scene].to_dict("records"),
                "known": pd.concat(known).to_dict("records"),
                "empties": empties.loc[empties["scene"] == scene, "radius"].tolist(),
                "seed": [SEED, index],
            }
        )
    return jobs


def oversized(data: Path = DATA) -> pd.DataFrame:
    """Up to three views of each Umbra tank mapped wider than 100 m that counts in training."""
    places = pd.read_csv(data / "places.csv")
    scenes = places.loc[places["role"] == "train", "scene"]
    visible = pd.read_csv(data / "visible.csv")
    mapped = pd.read_csv(data / "tanks.csv").set_index("osm_id")["diameter"]
    chosen = visible[
        visible["scene"].isin(scenes)
        & visible["scene"].str.startswith("UMBRA")
        & visible["counts"].astype(bool)
        & (visible["osm_id"].map(mapped) > OVERSIZED)
    ]
    views = []
    for _, rows in chosen.sort_values("scene").groupby("osm_id"):
        count = min(VIEWS, len(rows))
        views.append(rows.iloc[((np.arange(count) + 0.5) * len(rows) / count).astype(int)])
    columns = ["scene", "osm_id", "row", "col", "radius"]
    return pd.concat(views)[columns].assign(kind="oversized", group=-1).reset_index(drop=True)


def cells(folder: Path) -> list[tuple[dict, bytes]]:
    """The crops of laid sheets in the order of their numbers, with their rows of the key."""
    key = pd.read_csv(folder / "key" / "key.csv").sort_values("number")
    step, size = exam.CELL + exam.GAP, exam.ACROSS**2
    made, sheet, opened = [], None, None
    for row in key.to_dict("records"):
        number = row.pop("number")
        place = number % size
        left, top = step * (place % exam.ACROSS), step * (place // exam.ACROSS)
        if number // size != opened:
            opened = number // size
            sheet = Image.open(folder / "reader" / "sheets" / f"sheet_{opened:03d}.png")
            sheet.load()
        cell = sheet.crop((left, top, left + exam.CELL, top + exam.CELL))
        packed = io.BytesIO()
        cell.save(packed, "PNG")
        made.append((row, packed.getvalue()))
    return made


def parts(sheets: int, count: int = 8, size: int = exam.ACROSS**2) -> list[tuple[int, int]]:
    """First and last sheet of consecutive parts of nearly equal length."""
    return [(int(p[0]), int(p[-1])) for p in np.array_split(np.arange(sheets), count) if len(p)]


def answers_of(entries: list[str]) -> dict[str, pd.DataFrame]:
    """Readers from NAME=CSV entries; several files of one name are parts."""
    found: dict[str, list[pd.DataFrame]] = {}
    for entry in entries:
        name, path = entry.split("=", 1)
        found.setdefault(name, []).append(pd.read_csv(path))
    return {name: pd.concat(files, ignore_index=True) for name, files in found.items()}


def accepted(table: pd.DataFrame, pooled: pd.DataFrame, names: list[str]) -> tuple:
    """Boxes both readers call a tank, and the figures of the readers."""
    real, summary = exam.judge(table, names)
    crops = best(pooled)
    boxes = table[table["kind"] == "box"]
    yes = (boxes[names] == "yes").sum(axis=1)
    summary |= {"accepted_boxes": len(real), "one_reader_only": int((yes == 1).sum())}
    return crops[crops["group"].isin(real)].reset_index(drop=True), summary


def oversized_errors(table: pd.DataFrame, names: list[str], visible: pd.DataFrame) -> pd.DataFrame:
    """All images of an outline that both readers reject in most of its views."""
    views = table[table["kind"] == "oversized"]
    if views.empty:
        return pd.DataFrame(columns=["scene", "osm_id"])
    rejected = (views[names] == "no").all(axis=1).groupby(views["osm_id"]).mean()
    gone = visible["osm_id"].isin(rejected[rejected > 0.5].index)
    return visible.loc[gone, ["scene", "osm_id"]].sort_values(["scene", "osm_id"])


def metres(first: pd.DataFrame, lon: float, lat: float) -> np.ndarray:
    east = (first["lon"].to_numpy(float) - lon) * 111320 * np.cos(np.radians(lat))
    north = (first["lat"].to_numpy(float) - lat) * 110540
    return np.hypot(east, north)


def additions(
    boxes: pd.DataFrame,
    places: pd.DataFrame,
    frames: pd.DataFrame,
    mapped: pd.DataFrame,
    unmapped: pd.DataFrame,
) -> pd.DataFrame:
    """New rows of unmapped.csv, strongest first, none on a tank that is listed already."""
    frames = frames.set_index("scene")
    spots = places.set_index("scene")
    rows = []
    for scene, chosen in boxes.groupby("scene"):
        frame = Frame(**frames.loc[scene, list(Frame.__dataclass_fields__)].to_dict())
        shift = Placement(*(float(spots.at[scene, k]) for k in Placement._fields))
        outlines = dataset.outline(frame, shift, chosen[SIDES].to_numpy(float))
        rows.append(outlines.assign(port=spots.at[scene, "port"], score=chosen["score"].to_numpy()))
    listed = pd.concat([mapped, unmapped], ignore_index=True)[["lon", "lat", "diameter"]]
    number = 1 + max((int(name[3:]) for name in unmapped["osm_id"]), default=-1)
    added = []
    if rows:
        ordered = pd.concat(rows).sort_values("score", ascending=False, kind="stable")
        for tank in ordered.to_dict("records"):
            reach = dataset.CLOSEST * (listed["diameter"].to_numpy(float) + tank["diameter"]) / 2
            if (metres(listed, tank["lon"], tank["lat"]) < reach).any():
                continue
            listed.loc[len(listed)] = [tank["lon"], tank["lat"], tank["diameter"]]
            added.append(
                {
                    "osm_id": f"new{number + len(added):04d}",
                    "port": tank["port"],
                    "lon": round(tank["lon"], 7),
                    "lat": round(tank["lat"], 7),
                    "diameter": round(tank["diameter"], 1),
                    "height": round(tank["height"], 1),
                    "content": "",
                    "is_water": False,
                    "checked": False,
                }
            )
    return pd.DataFrame(added, columns=unmapped.columns)


def tile_boxes(labels: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The boxes of each tile and the number of the tile that owns each box."""
    found = []
    for row, col in corners:
        inside, _ = clip(labels - [col, row, col, row], TILE)
        found.append(inside[area(inside) > 0])
    owner = np.repeat(np.arange(len(found)), [len(one) for one in found])
    return (np.concatenate(found) if found else np.empty((0, 4))), owner


def relabelled(source: Path, frame: Frame, shift: Placement, tanks: pd.DataFrame) -> tuple:
    """A tile file with new boxes, and whether they differ from the old ones."""
    with np.load(source) as saved:
        content = {name: saved[name] for name in saved.files}
    labels = dataset.move(dataset.boxes(frame, tanks), shift, frame.pixel)
    boxes, owner = tile_boxes(labels, content["corners"])
    same = np.array_equal(boxes, content["boxes"]) and np.array_equal(owner, content["owner"])
    return content | {"boxes": boxes, "owner": owner}, not same


def duplicates(data: Path = DATA) -> set[str]:
    """Outlines that repeat another one and are left out of the training boxes."""
    path = data / "duplicates.csv"
    return set(pd.read_csv(path)["osm_id"]) if path.exists() else set()


def retile(source: Path, target: Path | None, commit: str = "", data: Path = DATA) -> dict:
    """The same tiles with the boxes of the training images redone; unchanged files are links.

    Without a target nothing is written. The result has the box count of each changed file.
    """
    places = pd.read_csv(data / "places.csv")
    spots = places[places["role"] == "train"].set_index("scene")
    frames = pd.read_csv(data / "frames.csv").set_index("scene")
    tanks = pd.concat(
        [pd.read_csv(data / f"{name}.csv") for name in ("tanks", "unmapped")], ignore_index=True
    )
    tanks = tanks[(tanks["diameter"] >= dataset.SMALLEST) & ~tanks["osm_id"].isin(duplicates(data))]
    errors = pd.read_csv(data / "label_errors.csv").to_dict("records")
    if target:
        target.mkdir(parents=True)
    changed = {}
    for path in sorted(source.glob("*.npz")):
        scene = path.stem
        differs = False
        if scene in spots.index:
            frame = Frame(**frames.loc[scene, list(Frame.__dataclass_fields__)].to_dict())
            shift = Placement(*(float(spots.at[scene, k]) for k in Placement._fields))
            chosen = tanks[~tanks["osm_id"].isin(dataset.rejected(errors, scene))]
            content, differs = relabelled(path, frame, shift, chosen)
        if differs:
            changed[scene] = len(content["boxes"])
        if not target:
            continue
        if differs:
            content["labels"] = np.array(commit)
            np.savez_compressed(target / path.name, **content)
        else:
            os.link(path, target / path.name)
    return changed


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as table:
        return list(csv.DictReader(table))


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as table:
        writer = csv.DictWriter(table, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def count_tiles(path: Path, changed: dict[str, int]) -> None:
    """Put the new box counts into the table of the tiles."""
    rows = read_rows(path)
    write_rows(path, [row | {"boxes": changed.get(row["scene"], row["boxes"])} for row in rows])


def append(path: Path, rows: pd.DataFrame) -> None:
    ending = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    with path.open("a", newline="") as table:
        rows.to_csv(table, header=False, index=False, lineterminator=ending)


def merge(folder: Path, entries: list[str], data: Path = DATA) -> dict:
    """Accepted tanks go to unmapped.csv, rejected wide outlines to label_errors.csv."""
    key, pooled = (pd.read_csv(folder / "key" / f"{name}.csv") for name in ("key", "pool"))
    answers = answers_of(entries)
    names = list(answers)
    table = exam.joined(key, answers)
    boxes, summary = accepted(table, pooled, names)
    places, _ = tables(data)
    read = ("frames", "tanks", "unmapped", "label_errors", "visible")
    frames, mapped, unmapped, listed, visible = (pd.read_csv(data / f"{n}.csv") for n in read)
    new = additions(boxes, places, frames, mapped, unmapped)
    append(data / "unmapped.csv", new)
    errors = oversized_errors(table, names, visible)
    old = set(zip(listed["scene"], listed["osm_id"], strict=True))
    errors = errors[
        [pair not in old for pair in zip(errors["scene"], errors["osm_id"], strict=True)]
    ]
    if len(errors):
        append(data / "label_errors.csv", errors.reindex(columns=listed.columns, fill_value=""))
        rows = dataset.strike(read_rows(data / "visible.csv"), errors.to_dict("records"))
        write_rows(data / "visible.csv", rows)
    views = table[table["kind"] == "oversized"]
    judged = best(pooled)["port"].value_counts()
    summary |= {
        "added_tanks": len(new),
        "ports": {
            port: {"judged": int(judged[port]), "added": int((new["port"] == port).sum())}
            for port in judged.index
        },
        "oversized": views[["number", "osm_id", "scene", *names]].to_dict("records"),
        "new_label_errors": errors.to_dict("records"),
    }
    (folder / "merge.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def require(truth: bool, what: str) -> None:
    if not truth:
        raise SystemExit(f"check failed: {what}")


def check_tables(old: dict[str, str], data: Path = DATA) -> dict:
    """Compare the tables with their old text: test rows and counted tanks must be the same."""
    now = {name: (data / f"{name}.csv").read_bytes().decode() for name in old}
    require(now["places"] == old["places"], "places.csv changed")
    require(now["unmapped"].startswith(old["unmapped"]), "old rows of unmapped.csv changed")
    require(now["label_errors"].startswith(old["label_errors"]), "old label errors changed")
    before, after = (pd.read_csv(io.StringIO(t["visible"])) for t in (old, now))
    places = pd.read_csv(io.StringIO(now["places"])).set_index("scene")
    keys = ["scene", "osm_id"]
    merged = before.merge(after, on=keys, how="outer", suffixes=("_old", ""), indicator=True)
    require(not (merged["_merge"] == "left_only").any(), "rows of visible.csv are gone")
    added = merged[merged["_merge"] == "right_only"]
    train = places.index[(places["role"] == "train") & places.index.str.startswith("ICEYE")]
    require(added["scene"].isin(train).all(), "new rows outside the ICEYE training images")
    require(not added["counts"].astype(bool).any(), "a new row counts")
    kept = merged[merged["_merge"] == "both"]
    for name in ("row", "col", "radius"):
        require((kept[name] == kept[f"{name}_old"]).all(), f"{name} of an old row changed")
    errors = pd.read_csv(io.StringIO(now["label_errors"]))
    struck = set(zip(errors["scene"], errors["osm_id"], strict=True))
    moved = kept[kept["counts"].astype(bool) != kept["counts_old"].astype(bool)]
    require(set(zip(moved["scene"], moved["osm_id"], strict=True)) <= struck, "counts changed")
    test = places.index[places["role"] == "test"]
    require(not merged.loc[merged["scene"].isin(test), "_merge"].eq("right_only").any(), "test")
    require(not moved["scene"].isin(test).any(), "test rows changed")
    counted = after[after["scene"].isin(train) & after["counts"].astype(bool)]
    was = before[before["scene"].isin(train) & before["counts"].astype(bool)]
    require(set(map(tuple, counted[keys].values)) == set(map(tuple, was[keys].values)), "ICEYE")
    return {"counted_iceye": len(counted), "new_rows": len(added), "no_longer_counted": len(moved)}


def check_tiles(source: Path, target: Path, data: Path = DATA) -> dict:
    """Same files, pixels and corners; validation files must be links."""
    places = pd.read_csv(data / "places.csv")
    train = set(places.loc[places["role"] == "train", "scene"])
    names = sorted(path.name for path in source.iterdir())
    require(names == sorted(path.name for path in target.iterdir()), "files differ")
    changed = []
    for name in names:
        if os.path.samefile(source / name, target / name):
            continue
        require(Path(name).stem in train, f"{name} is not a training file")
        for part in ("pixels", "corners"):
            with np.load(source / name) as first, np.load(target / name) as second:
                require(np.array_equal(first[part], second[part]), f"{part} of {name}")
        changed.append(name)
    return {"files": len(names), "linked": len(names) - len(changed), "changed": changed}


def old_tables(base: str) -> dict[str, str]:
    names = ("places", "visible", "unmapped", "label_errors")
    return {
        name: subprocess.check_output(["git", "show", f"{base}:data/{name}.csv"], cwd=ROOT).decode()
        for name in names
    }


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("merge", help="answers to unmapped.csv and label_errors.csv")
    step.add_argument("--crops", type=Path, required=True)
    step.add_argument("--answers", nargs="+", required=True, metavar="NAME=CSV")
    step = steps.add_parser("tiles", help="tiles with the new boxes")
    step.add_argument("--source", type=Path, required=True)
    step.add_argument("--target", type=Path, help="left out: only list the files that differ")
    step.add_argument("--commit", default="", help="commit of the labels")
    step = steps.add_parser("check", help="what must not have changed")
    step.add_argument("--base", default="main", help="commit of the old tables")
    step.add_argument("--source", type=Path, required=True)
    step.add_argument("--target", type=Path, required=True)
    options = parser.parse_args(arguments)
    if options.step == "merge":
        summary = merge(options.crops, options.answers)
        summary.pop("ports")
        print(json.dumps(summary, indent=1))
    elif options.step == "tiles":
        if options.target and not options.commit:
            parser.error("--target needs --commit")
        changed = retile(options.source, options.target, options.commit)
        print(json.dumps(changed, indent=1))
        print(len(changed), "files changed,", sum(changed.values()), "boxes in them")
        if options.target:
            count_tiles(DATA / "tiles.csv", changed)
            print(shutil.disk_usage(options.target).free // 10**6, "MB free")
    else:
        print(json.dumps(check_tables(old_tables(options.base)), indent=1))
        print(json.dumps(check_tiles(options.source, options.target), indent=1))


if __name__ == "__main__":
    main()
