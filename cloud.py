"""Heavy steps on Modal: redraw the radar images, train the finder, run it on whole ports."""

import csv
import json
import re
from pathlib import Path

import modal

ROOT = Path("/work")
app = modal.App("floatline")
volume = modal.Volume.from_name("floatline", create_if_missing=True)
base = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy>=2.2", "pandas>=2.2", "rasterio>=1.4", "scipy>=1.15", "pillow>=11")
    .env({"GDAL_NUM_THREADS": "ALL_CPUS", "VSI_CACHE": "TRUE", "GDAL_HTTP_MAX_RETRY": "5"})
)
light = base.add_local_python_source("tanks")
heavy = (
    base.apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("rfdetr[train,augment]==1.14.1")
    .add_local_python_source("tanks")
)
EMPTY_SHARE = 0.5
MIN_SEEN = 0.9
GUIDES = 40
SURE_WALL = 0.04
GPUS = 3
LABELS = "v3"
TILES = f"tiles_{LABELS}"
MAP_TILES = f"tiles_map_{LABELS}"
LABEL_FILES = [
    f"data/{name}.csv"
    for name in ("tanks", "unmapped", "places", "label_errors", "left_out", "duplicates")
]


def load_frame(scene: str):
    from tanks.frame import Frame

    note = json.loads((ROOT / "scenes" / f"{scene}.json").read_text())
    return Frame(**{key: value for key, value in note.items() if key != "scene"})


@app.function(
    image=light,
    volumes={ROOT: volume},
    cpu=2,
    memory=6144,
    timeout=1800,
    max_containers=20,
)
def redraw(scene: dict) -> dict:
    from tanks.render import render
    from tanks.terrain import Ground

    target = ROOT / "scenes" / f"{scene['scene']}.tif"
    note = target.with_suffix(".json")
    if note.exists():
        return json.loads(note.read_text())
    target.parent.mkdir(parents=True, exist_ok=True)
    box = tuple(float(scene[side]) for side in ("west", "south", "east", "north"))
    frame = render(f"/vsicurl/{scene['url']}", box, Ground(box), target)
    result = {"scene": scene["scene"], **frame.as_dict()}
    note.write_text(json.dumps(result))
    volume.commit()
    return result


@app.function(image=light, cpu=4, memory=8192, timeout=1800)
def draw(scene: dict, view: dict) -> bytes:
    from tanks.frame import Frame
    from tanks.render import render
    from tanks.terrain import Ground

    box = tuple(float(scene[side]) for side in ("west", "south", "east", "north"))
    target = Path("/tmp/picture.tif")
    render(f"/vsicurl/{scene['url']}", box, Ground(box), target, Frame(**view))
    return target.read_bytes()


@app.function(
    image=light, volumes={ROOT: volume}, cpu=2, memory=8192, timeout=900, max_containers=20
)
def place(scene: dict, outlines: str, spot: dict | None = None) -> tuple[dict, list[dict]]:
    import io

    import pandas as pd
    import rasterio

    from tanks import dataset, rings

    with rasterio.open(ROOT / "scenes" / f"{scene['scene']}.tif") as source:
        image = source.read(1)
    tanks = pd.read_csv(io.StringIO(outlines))
    frame = load_frame(scene["scene"])
    if spot:
        found = rings.Placement(*(float(spot[key]) for key in rings.Placement._fields))
    else:
        found = dataset.locate(image, frame, tanks[tanks["mapped"]])
    spot = {
        "scene": scene["scene"],
        "port": scene["port"],
        "role": scene["role"],
        "area_km2": round(float((image > 0).sum()) * frame.pixel**2 / 1e6, 2),
        **found._asdict(),
    }
    seen = dataset.visible(image, frame, tanks, found).to_dict("records")
    return spot, [{"scene": scene["scene"], **tank} for tank in seen]


@app.function(
    image=light, volumes={ROOT: volume}, cpu=2, memory=8192, timeout=900, max_containers=20
)
def cut_tiles(
    scene: dict,
    outlines: str,
    spot: dict,
    folder: str,
    errors: set[str],
    labels: str,
    empty_share: float,
    smallest: float = 8.0,
    share: float = 0.0,
) -> dict:
    import io

    import numpy as np
    import pandas as pd
    import rasterio

    from tanks import dataset, rings

    frame = load_frame(scene["scene"])
    tanks = pd.read_csv(io.StringIO(outlines))
    with rasterio.open(ROOT / "scenes" / f"{scene['scene']}.tif") as source:
        image = source.read(1)
    shift = rings.Placement(*(float(spot[key]) for key in rings.Placement._fields))
    tanks = tanks[(tanks["diameter"] >= smallest) & ~tanks["osm_id"].isin(errors)]
    outlined = dataset.move(dataset.boxes(frame, tanks), shift, frame.pixel)
    tiles = dataset.cut(image, outlined, empty_share, seed=0, share=share)
    target = ROOT / folder / f"{scene['scene']}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        pixels=np.array([tile.pixels for tile in tiles], "uint8"),
        corners=np.array([(tile.row, tile.col) for tile in tiles], int).reshape(-1, 2),
        owner=np.repeat(np.arange(len(tiles)), [len(tile.boxes) for tile in tiles]),
        boxes=np.concatenate([tile.boxes for tile in tiles]) if tiles else np.empty((0, 4)),
        labels=labels,
    )
    volume.commit()
    return {
        "scene": scene["scene"],
        "port": scene["port"],
        "tiles": len(tiles),
        "boxes": sum(len(tile.boxes) for tile in tiles),
    }


def labels_of(folder: Path, scenes: list[str]) -> str:
    import numpy as np

    found = set()
    for scene in scenes:
        with np.load(folder / f"{scene}.npz") as saved:
            found.add(str(saved["labels"]) if "labels" in saved.files else "unknown")
    return ",".join(sorted(found))


def saved_recipe(name: str) -> dict:
    note = ROOT / "models" / name / "run.json"
    return json.loads(note.read_text())["recipe"] if note.exists() else {}


@app.function(
    image=heavy, volumes={ROOT: volume}, gpu="A10G", cpu=6, memory=24576, timeout=4 * 3600
)
def train(
    name: str,
    folder: str,
    chosen: dict[str, list[str]],
    epochs: int,
    seed: int,
    rate: float,
    recipe: dict,
    fold: int,
    held: list[str],
) -> dict:
    import shutil
    from dataclasses import asdict

    from tanks import finder

    settings = finder.Recipe(**recipe)
    output = finder.train(
        ROOT / folder, chosen, Path("/tmp/finder"), epochs, seed, rate, recipe=settings
    )
    target = ROOT / "models" / name
    target.mkdir(parents=True, exist_ok=True)
    for file in ("checkpoint_best_total.pth", "metrics.csv", "training_config.json"):
        if (output / file).exists():
            shutil.copy(output / file, target / file)
    note = {
        "recipe": asdict(settings),
        "seed": seed,
        "fold": None if fold < 0 else fold,
        "held_ports": held,
        "label_commit": labels_of(ROOT / folder, [s for part in chosen.values() for s in part]),
        "epochs": epochs,
        "rate": rate,
        "folder": folder,
        "images": chosen,
    }
    (target / "run.json").write_text(json.dumps(note, indent=1))
    volume.commit()
    return {"name": name, "files": sorted(path.name for path in output.iterdir())}


@app.function(
    image=heavy,
    volumes={ROOT: volume},
    gpu="A10G",
    cpu=4,
    memory=16384,
    timeout=3600,
    max_containers=GPUS,
)
def find(name: str, scenes: list[str], recipe: dict, flip: bool, floor: float) -> list[dict]:
    import rasterio

    from tanks import finder

    settings = finder.Recipe(**(recipe or saved_recipe(name)))
    model = finder.open_model(ROOT / "models" / name / "checkpoint_best_total.pth", settings)
    lower = "" if floor == finder.FLOOR else f"_{floor}"
    folder = ROOT / "finds" / ((f"{name}_flip" if flip else name) + lower)
    rows = []
    for scene in scenes:
        saved = folder / f"{scene}.json"
        if not saved.exists():
            with rasterio.open(ROOT / "scenes" / f"{scene}.tif") as source:
                finds = finder.rows(scene, *finder.find(model, source.read(1), flip, floor))
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(finds))
            volume.commit()
        rows += json.loads(saved.read_text())
    return rows


@app.function(image=light, volumes={ROOT: volume}, cpu=1, memory=8192, timeout=1800)
def find_simply(scene: str, most: int = 0) -> list[dict]:
    import rasterio
    from rasterio.enums import Resampling

    from tanks import baseline

    frame = load_frame(scene)
    with rasterio.open(ROOT / "scenes" / f"{scene}.tif") as source:
        half = (frame.size // 2, frame.size // 2)
        image = source.read(1, out_shape=half, resampling=Resampling.average)
    finds = baseline.search(image, 2 * frame.pixel)
    if most:
        finds = finds.head(most)
    finds[["row", "col", "radius"]] *= 2
    return [{"scene": scene, **row} for row in finds.round(3).to_dict("records")]


@app.function(
    image=light, volumes={ROOT: volume}, cpu=1, memory=8192, timeout=900, max_containers=10
)
def crop(job: dict) -> list[tuple[dict, bytes]]:
    import rasterio

    from tanks import exam

    with rasterio.open(ROOT / "scenes" / f"{job['scene']}.tif") as source:
        return exam.crops_of(source.read(1), job)


@app.function(image=light, volumes={ROOT: volume}, cpu=4, memory=8192, timeout=1800)
def close_ups(scene: dict, tanks: list[dict]) -> bytes:
    import io
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import rasterio
    from rasterio.transform import RPCTransformer

    from tanks import patches
    from tanks.terrain import Ground

    ground = Ground(tuple(float(scene[side]) for side in ("west", "south", "east", "north")))
    local = threading.local()

    def one(tank: dict):
        if not hasattr(local, "source"):
            local.source = rasterio.open(f"/vsicurl/{scene['url']}")
            local.transformer = RPCTransformer(local.source.rpcs)
        lon, lat = float(tank["lon"]), float(tank["lat"])
        height = float(ground(lon, lat))
        return patches.patch(local.source, local.transformer, lon, lat, height)

    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(one, tanks))
    packed = io.BytesIO()
    np.savez_compressed(
        packed,
        osm_id=[tank["osm_id"] for tank in tanks],
        amplitude=np.array([picture for picture, _ in answers], "float16"),
        layover=[layover for _, layover in answers],
    )
    return packed.getvalue()


@app.function(image=light, volumes={ROOT: volume}, cpu=8, memory=16384, timeout=3000)
def measure(scene: dict, tanks: list[dict]) -> list[dict]:
    import io
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict

    import numpy as np

    from tanks import rings

    with np.load(io.BytesIO(close_ups.local(scene, tanks))) as saved:
        amplitude, layover = saved["amplitude"].astype("float32"), saved["layover"]
    seen = np.flatnonzero((amplitude > 0).mean((1, 2)) > MIN_SEEN)
    radius = np.array([float(tank["diameter"]) / 2 for tank in tanks])
    walls = [tank.get("settled_wall") for tank in tanks]
    reach = rings.FOUND if "score" in tanks[0] else rings.MAPPED
    with ProcessPoolExecutor(8) as pool:
        pictures = dict(zip(seen, pool.map(rings.contrast, amplitude[seen]), strict=True))
        guides = sorted(seen, key=lambda index: -radius[index])[:GUIDES]
        offset = rings.align([pictures[i] for i in guides], [radius[i] for i in guides])[:2]
        jobs = [
            pool.submit(rings.read, pictures[i], radius[i], layover[i], offset, walls[i], reach)
            for i in seen
        ]
        readings = [job.result() for job in jobs]
    return [
        {
            "scene": scene["scene"],
            "osm_id": tanks[index]["osm_id"],
            "layover": round(float(layover[index]), 4),
            "shift_up": offset[0],
            "shift_side": offset[1],
            **{key: round(value, 3) for key, value in asdict(reading).items()},
            "shows_roof": reading.shows_roof,
        }
        for index, reading in zip(seen, readings, strict=True)
    ]


def read(path: str) -> list[dict]:
    with open(path, newline="") as table:
        return list(csv.DictReader(table))


def write(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as table:
        writer = csv.DictWriter(table, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@app.local_entrypoint()
def prepare(only: str = ""):
    chosen = [scene for scene in read("data/scenes.csv") if re.search(only, scene["scene"])]
    frames = []
    for answer in redraw.map(chosen, return_exceptions=True):
        if isinstance(answer, Exception):
            print("failed", repr(answer)[:300])
        else:
            frames.append(answer)
    if frames and not only:
        write("data/frames.csv", sorted(frames, key=lambda frame: frame["scene"]))
    print(len(frames), "of", len(chosen), "images redrawn")


def sort_out(answers: list) -> list[dict]:
    failed = [repr(answer)[:300] for answer in answers if isinstance(answer, Exception)]
    print(len(answers) - len(failed), "images done", *failed)
    return [answer for answer in answers if not isinstance(answer, Exception)]


def every_outline() -> str:
    import pandas as pd

    parts = {True: "data/tanks.csv", False: "data/unmapped.csv"}
    tables = [pd.read_csv(path).assign(mapped=mapped) for mapped, path in parts.items()]
    return pd.concat(tables, ignore_index=True).to_csv(index=False)


def checked(path: str) -> list[dict]:
    rows = read(path)
    known = {scene["scene"] for scene in read("data/scenes.csv")}
    unknown = sorted({row["scene"] for row in rows} - known)
    if unknown:
        raise ValueError(f"unknown images in {path}: {', '.join(unknown)}")
    return rows


def label_errors() -> list[dict]:
    return checked("data/label_errors.csv")


def left_out() -> set[str]:
    return {row["scene"] for row in checked("data/left_out.csv")}


def frozen_folds():
    import pandas as pd

    path = Path("data/folds.csv")
    return pd.read_csv(path) if path.exists() else None


def fold_inputs() -> tuple:
    import pandas as pd

    tables = (pd.read_csv(f"data/{name}.csv") for name in ("visible", "places"))
    return (read("data/scenes.csv"), *tables)


def training_images(satellites: list[str], fold: int) -> tuple[dict[str, list[str]], list[str]]:
    from tanks import dataset, finder, folds

    if fold < 0:
        placed = dataset.usable(read("data/scenes.csv"), read("data/places.csv"))
        return finder.choose(placed, satellites), []
    return folds.fold(*fold_inputs(), fold, satellites, frozen_folds())


def search_images(role: str, only: str, fold: int) -> list[str]:
    from tanks import dataset, folds

    placed = dataset.usable(read("data/scenes.csv"), read("data/places.csv"))
    chosen = [s for s in placed if s["role"] == role and re.search(only, s["scene"])]
    if fold >= 0:
        if role != "train":
            raise ValueError(f"a fold holds out train ports, not {role} ports")
        _, held = folds.fold(*fold_inputs(), fold, frozen=frozen_folds())
        chosen = [s for s in chosen if s["port"] in held and s["satellite"] == folds.SPLIT]
    return [scene["scene"] for scene in chosen]


def finds_path(name: str, role: str, flip: bool, fold: int) -> str:
    held = "" if fold < 0 else f"_fold{fold}"
    mirrored = "_flip" if flip else ""
    return f"cache/finds_{name}{held}{mirrored}_{role}.csv"


def label_commit() -> str:
    import subprocess

    def git(*words: str) -> str:
        return subprocess.check_output(["git", *words, "--", *LABEL_FILES], text=True).strip()

    changed = "+changes" if git("status", "--porcelain") else ""
    return git("log", "-1", "--format=%H") + changed


@app.local_entrypoint()
def align(keep: bool = False, training: bool = False):
    """Rebuild the tables; with training, only the rows of the ICEYE training images."""
    from tanks import dataset, rings

    if training and not keep:
        raise SystemExit("--training needs --keep")

    outlines = every_outline()
    errors, gone = label_errors(), left_out()
    chosen = [
        scene
        for scene in read("data/scenes.csv")
        if scene["role"] != "measure" and scene["scene"] not in gone
    ]
    if training:
        chosen = [s for s in chosen if s["role"] == "train" and s["satellite"] == "ICEYE"]
    spots = {}
    if keep:
        spots = {spot["scene"]: spot for spot in read("data/places.csv")}
        chosen = dataset.usable(chosen, list(spots.values()))
    jobs = [(scene, outlines, spots.get(scene["scene"])) for scene in chosen]
    answers = sort_out(list(place.starmap(jobs, return_exceptions=True)))
    if len(answers) != len(chosen):
        raise SystemExit("nothing written")
    answers.sort(key=lambda answer: answer[0]["scene"])
    kept = [
        (spot, seen)
        for spot, seen in answers
        if dataset.aligned(rings.Placement(*(float(spot[k]) for k in rings.Placement._fields)))
    ]
    seen = dataset.strike([tank for _, tanks in kept for tank in tanks], errors)
    if training:
        seen = dataset.replaced(read("data/visible.csv"), seen)
    else:
        write("data/places.csv", [spot for spot, _ in kept])
    write("data/visible.csv", seen)
    for role in sorted({scene["role"] for scene in chosen}):
        done = sum(spot["role"] == role for spot, _ in kept)
        print(role, done, "of", sum(s["role"] == role for s in chosen), "images aligned")


@app.local_entrypoint()
def strike():
    from tanks import dataset

    errors, gone = label_errors(), left_out()
    for path, rows in (
        ("data/places.csv", read("data/places.csv")),
        ("data/visible.csv", dataset.strike(read("data/visible.csv"), errors)),
    ):
        write(path, [row for row in rows if row["scene"] not in gone])


@app.local_entrypoint()
def freeze():
    from tanks import folds

    folds.freeze(*fold_inputs(), Path("data/folds.csv"))


@app.local_entrypoint()
def tile(
    mapped_only: bool = False,
    empty_share: float = EMPTY_SHARE,
    smallest: float = 8.0,
    share: float = 0.0,
    satellite: str = "",
    folder: str = "",
):
    """With folder, cut into it and leave data/tiles.csv as it is."""
    from tanks import dataset, relabel

    outlines = Path("data/tanks.csv").read_text() if mapped_only else every_outline()
    usual = empty_share == EMPTY_SHARE
    named = bool(folder)
    folder = folder or (MAP_TILES if mapped_only else TILES) + ("" if usual else "_empty")
    spots = {spot["scene"]: spot for spot in read("data/places.csv")}
    errors, commit = label_errors(), label_commit()
    placed = dataset.usable(read("data/scenes.csv"), list(spots.values()))
    jobs = [
        (
            scene,
            outlines,
            spots[scene["scene"]],
            folder,
            dataset.rejected(errors, scene["scene"]) | relabel.duplicates(Path("data")),
            commit,
            empty_share,
            smallest,
            share,
        )
        for scene in placed
        if scene["role"] in ("train", "tune") and satellite in ("", scene["satellite"])
    ]
    rows = sort_out(list(cut_tiles.starmap(jobs, return_exceptions=True)))
    if usual and not mapped_only and not named:
        write("data/tiles.csv", sorted(rows, key=lambda row: row["scene"]))
    total = {key: sum(row[key] for row in rows) for key in ("tiles", "boxes")}
    print(total["tiles"], "tiles", total["boxes"], "boxes in", folder)


@app.local_entrypoint()
def learn(
    name: str,
    satellites: str = "ICEYE,Umbra",
    folder: str = TILES,
    epochs: int = 10,
    seed: int = 0,
    rate: float = 1e-4,
    recipe: str = "",
    fold: int = -1,
):
    from dataclasses import asdict

    from tanks import finder

    chosen, held = training_images(satellites.split(","), fold)
    settings = asdict(finder.read_recipe(recipe))
    print(train.remote(name, folder, chosen, epochs, seed, rate, settings, fold, held))


def save_finds(path: Path, answers, floor: float, whole: bool) -> int:
    """Write the finds image by image; a whole search is written only when nothing failed."""
    part, count, failed = path.with_suffix(".part"), 0, []
    path.parent.mkdir(parents=True, exist_ok=True)
    with part.open("w", newline="") as table:
        writer = None
        for answer in answers:
            if isinstance(answer, Exception):
                failed.append(repr(answer)[:300])
                continue
            rows = [row for row in answer if row["score"] >= floor]
            if rows and writer is None:
                writer = csv.DictWriter(table, rows[0].keys())
                writer.writeheader()
            if rows:
                writer.writerows(rows)
            count += len(rows)
    if failed:
        print("failed", *failed)
    if failed and whole:
        part.unlink()
        raise SystemExit("nothing written")
    part.replace(path)
    return count


@app.local_entrypoint()
def search(
    name: str,
    role: str,
    only: str = "",
    recipe: str = "",
    flip: bool = False,
    fold: int = -1,
    exam: bool = False,
    most: int = 0,
):
    from dataclasses import asdict

    from tanks import exam as test
    from tanks import finder

    test.guard([role], exam)
    sealed = role == test.TEST
    if sealed and (only or fold >= 0 or most):
        raise SystemExit("role test is searched whole")
    chosen = search_images(role, only, fold)
    floor = test.FLOOR if sealed else finder.FLOOR
    if name == "simple":
        answers = find_simply.map(chosen, kwargs={"most": most}, return_exceptions=True)
    else:
        settings = asdict(finder.read_recipe(recipe)) if recipe else {}
        jobs = [
            (name, chosen[s::GPUS], settings, flip, floor) for s in range(min(GPUS, len(chosen)))
        ]
        answers = find.starmap(jobs, return_exceptions=True)
    path = Path(finds_path(name, role, flip, fold))
    count = save_finds(path, answers, floor if sealed and name != "simple" else 0, sealed)
    print(count, "boxes in", path)


@app.local_entrypoint()
def crops(seeds: str, role: str = "test", exam: bool = False, fold: int = -1, out: str = ""):
    from tanks import exam as test

    roles = role.split(",")
    test.guard(roles, exam)
    sealed = test.TEST in roles
    if sealed and (fold >= 0 or out):
        raise SystemExit("role test takes no --fold and no --out")
    work = Path(out) if out else test.CACHE / "exam" / (test.TEST if sealed else "dry")
    target = work / "crops"
    if (target / "reader" / "sheets").exists():
        raise SystemExit(f"{target} holds crops already")
    places, visible = test.tables(roles)
    half = None if fold < 0 else fold
    found = test.methods(places, seeds.split(","), half, work / "pool")
    pooled = test.pool(places, visible, found)
    jobs = test.plan(places, visible, pooled)
    made = [pair for part in crop.map(jobs) for pair in part]
    print(test.lay(made, pooled, target), "in", target)


@app.local_entrypoint()
def relabel_crops(out: str):
    """Cut and lay out the crops of the check of unmatched boxes on the training images."""
    from tanks import exam, relabel

    target = Path(out)
    if (target / "reader" / "sheets").exists():
        raise SystemExit(f"{target} holds crops already")
    places, visible = relabel.tables()
    found = relabel.proposals(exam.CACHE)
    pooled = relabel.pool(places, visible, found)
    jobs = relabel.plan(places, visible, pooled, found)
    made = [pair for part in crop.map(jobs) for pair in part]
    print(exam.lay(made, pooled, target), "in", target)


@app.local_entrypoint()
def relabel_oversized(out: str):
    """Mix views of the widest Umbra tanks into crops that no reader has seen yet."""
    import shutil

    import pandas as pd

    from tanks import exam, relabel

    target = Path(out)
    if list((target / "reader").glob("answers*")):
        raise SystemExit(f"{target} has answers already")
    visible = pd.read_csv("data/visible.csv")
    views = relabel.oversized()
    jobs = [
        {
            "scene": scene,
            "items": rows.to_dict("records"),
            "known": visible[visible["scene"] == scene].to_dict("records"),
            "empties": 0,
            "seed": 0,
        }
        for scene, rows in views.groupby("scene")
    ]
    made = relabel.cells(target) + [pair for part in crop.map(jobs) for pair in part]
    pooled = pd.read_csv(target / "key" / "pool.csv")
    shutil.rmtree(target / "reader" / "sheets")
    print(exam.lay(made, pooled, target), "in", target)


@app.local_entrypoint()
def picture(
    only: str, name: str, lon: float, lat: float, size: int = 4096, pixel: float = 1.0, up: str = ""
):
    bearings = {row["scene"]: float(row["bearing"]) for row in read("data/frames.csv")}
    for scene in read("data/scenes.csv"):
        if re.search(only, scene["scene"]):
            bearing = bearings[scene["scene"]] if up == "satellite" else 0
            view = dict(lon=lon, lat=lat, bearing=bearing, layover=0, size=size, pixel=pixel)
            target = Path("cache/pictures") / f"{name}_{scene['scene']}.tif"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(draw.remote(scene, view))
            print(target)


@app.local_entrypoint()
def zoom(only: str, tanks: str, scenes: str = "data/scenes.csv"):
    chosen = [scene for scene in read(scenes) if re.search(only, scene["scene"])]
    wanted = read(tanks)
    for scene, packed in zip(chosen, close_ups.map(chosen, kwargs={"tanks": wanted}), strict=True):
        target = Path("cache/close_ups") / f"{scene['scene']}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(packed)
        print(target.name, round(len(packed) / 1e6), "MB")


def settled(rows: list[dict], tanks: list[dict]) -> list[dict]:
    from statistics import median

    sizes = []
    for tank in tanks:
        sure = [r for r in rows if r["osm_id"] == tank["osm_id"] and r["wall_margin"] >= SURE_WALL]
        if sure:
            width, wall = (median(row[key] for row in sure) for key in ("radius", "wall"))
            sizes.append({**tank, "diameter": 2 * width, "settled_wall": wall})
    return sizes


@app.local_entrypoint()
def gauge(only: str, tanks: str, output: str, scenes: str = "data/scenes.csv"):
    chosen = [scene for scene in read(scenes) if re.search(only, scene["scene"])]
    wanted = read(tanks)
    for name in ("single", "settled"):
        answers = list(measure.map(chosen, kwargs={"tanks": wanted}, return_exceptions=True))
        failed = [repr(answer)[:200] for answer in answers if isinstance(answer, Exception)]
        rows = [row for answer in answers if not isinstance(answer, Exception) for row in answer]
        print(name, len(answers) - len(failed), "images,", len(rows), "readings", *failed)
        write(output.replace(".csv", f"_{name}.csv"), rows)
        wanted = settled(rows, wanted)
