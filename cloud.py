"""Heavy steps on Modal: redraw the radar images, train the finder, run it on whole ports."""

import csv
import json
import re
from dataclasses import asdict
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
GPUS = 3
SMALLEST_TANK_M, FILLED_SHARE = 12.0, 0.5
TILES = "tiles_v5"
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
    smallest: float,
    share: float,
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
    tiles = dataset.cut(image, outlined, EMPTY_SHARE, seed=0, share=share)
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


@app.function(
    image=heavy, volumes={ROOT: volume}, gpu="A10G", cpu=6, memory=24576, timeout=4 * 3600
)
def train(model: dict, images: list[str]) -> str:
    import shutil

    from tanks import finder

    output = finder.train(
        ROOT / model["tiles"],
        images,
        Path("/tmp/finder"),
        model["epochs"],
        model["seed"],
        model["rate"],
        schedule=model["schedule"],
    )
    target = ROOT / "models" / model["name"]
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(output / f"epoch_{model['epochs'] - 1}.pth", target / "model.pth")
    for file in ("metrics.csv", "training_config.json"):
        if (output / file).exists():
            shutil.copy(output / file, target / file)
    note = model | {"label_commit": labels_of(ROOT / model["tiles"], images), "images": images}
    (target / "run.json").write_text(json.dumps(note, indent=1))
    volume.commit()
    return str(target / "model.pth")


@app.function(
    image=heavy,
    volumes={ROOT: volume},
    gpu="A10G",
    cpu=4,
    memory=16384,
    timeout=3600,
    max_containers=GPUS,
)
def find(name: str, scenes: list[str]) -> list[dict]:
    import rasterio

    from tanks import finder

    model = finder.open_model(ROOT / "models" / name / "model.pth")
    rows = []
    for scene in scenes:
        saved = ROOT / "finds" / name / f"{scene}.json"
        if not saved.exists():
            with rasterio.open(ROOT / "scenes" / f"{scene}.tif") as source:
                finds = finder.rows(scene, *finder.find(model, source.read(1)))
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(finds))
            volume.commit()
        rows += json.loads(saved.read_text())
    return rows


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


def model_of(name: str) -> dict:
    """One model of experiments/last_runs.csv, such as NEW_s0_A or FINAL_s0_all."""
    from tanks import last

    models = {model.name: model for model in last.models(Path(last.RUNS), every=True)}
    if name not in models:
        raise SystemExit(f"no model {name} in {last.RUNS.name}; known: {', '.join(models)}")
    return asdict(models[name])


def label_commit() -> str:
    import subprocess

    def git(*words: str) -> str:
        return subprocess.check_output(["git", *words, "--", *LABEL_FILES], text=True).strip()

    changed = "+changes" if git("status", "--porcelain") else ""
    return git("log", "-1", "--format=%H") + changed


@app.local_entrypoint()
def align(keep: bool = False):
    """Rebuild the tables; with keep, from the shifts already found."""
    from tanks import dataset, rings

    outlines = every_outline()
    errors, gone = label_errors(), left_out()
    chosen = [
        scene
        for scene in read("data/scenes.csv")
        if scene["role"] != "measure" and scene["scene"] not in gone
    ]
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
    write("data/places.csv", [spot for spot, _ in kept])
    write("data/visible.csv", seen)
    for role in sorted({scene["role"] for scene in chosen}):
        done = sum(spot["role"] == role for spot, _ in kept)
        print(role, done, "of", sum(s["role"] == role for s in chosen), "images aligned")


@app.local_entrypoint()
def tile(
    smallest: float = SMALLEST_TANK_M,
    share: float = FILLED_SHARE,
    satellite: str = "",
    folder: str = TILES,
):
    """Cut the training tiles; data/tiles.csv is written when all images go to the usual folder."""
    from tanks import dataset

    spots = {spot["scene"]: spot for spot in read("data/places.csv")}
    errors, commit, outlines = label_errors(), label_commit(), every_outline()
    placed = dataset.usable(read("data/scenes.csv"), list(spots.values()))
    jobs = [
        (
            scene,
            outlines,
            spots[scene["scene"]],
            folder,
            dataset.rejected(errors, scene["scene"]) | dataset.duplicates(Path("data")),
            commit,
            smallest,
            share,
        )
        for scene in placed
        if scene["role"] in ("train", "tune") and satellite in ("", scene["satellite"])
    ]
    rows = sort_out(list(cut_tiles.starmap(jobs, return_exceptions=True)))
    if folder == TILES and not satellite:
        write("data/tiles.csv", sorted(rows, key=lambda row: row["scene"]))
    total = {key: sum(row[key] for row in rows) for key in ("tiles", "boxes")}
    print(total["tiles"], "tiles", total["boxes"], "boxes in", folder)


@app.local_entrypoint()
def learn(name: str):
    """Train one model of experiments/last_runs.csv."""
    from tanks import folds

    model = model_of(name)
    training, _ = folds.images(model["group"])
    print(train.remote(model, training))


def save_finds(path: Path, answers) -> int:
    """Write the finds of all images, or nothing when a search failed."""
    answers = list(answers)
    failed = [repr(answer)[:300] for answer in answers if isinstance(answer, Exception)]
    if failed:
        print("failed", *failed)
        raise SystemExit("nothing written")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [row for answer in answers for row in answer]
    with path.open("w", newline="") as table:
        writer = csv.DictWriter(table, ["scene", "left", "top", "right", "bottom", "score"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


@app.local_entrypoint()
def search(name: str, only: str = ""):
    """Search whole images: the ports a model did not train on, or with FINAL any image."""
    from tanks import dataset, folds

    group = model_of(name)["group"]
    if group == folds.EVERY:
        placed = dataset.usable(read("data/scenes.csv"), read("data/places.csv"))
        chosen = [scene["scene"] for scene in placed]
    else:
        chosen = folds.images(group)[1]
    chosen = [scene for scene in chosen if re.search(only, scene)]
    jobs = [(name, chosen[start::GPUS]) for start in range(min(GPUS, len(chosen)))]
    path = Path("cache/finds") / name / "finds.csv"
    count = save_finds(path, find.starmap(jobs, return_exceptions=True))
    print(count, "boxes in", path)
