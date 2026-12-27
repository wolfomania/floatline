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
SIDES = ("left", "top", "right", "bottom")
AUGMENTATION = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.15, "contrast_limit": 0.2, "p": 0.5},
    "GaussianBlur": {"blur_limit": (3, 7), "p": 0.3},
}


def load_frame(scene: str):
    from tanks.frame import Frame

    note = json.loads((ROOT / "scenes" / f"{scene}.json").read_text())
    return Frame(**{key: value for key, value in note.items() if key != "scene"})


def load_tiles(scene: str) -> list:
    import numpy as np

    from tanks.dataset import Tile

    with np.load(ROOT / "tiles" / f"{scene}.npz") as saved:
        pixels, corners, owner, boxes = (saved[k] for k in ("pixels", "corners", "owner", "boxes"))
    return [
        (scene, Tile(int(row), int(col), pixels[index], boxes[owner == index]))
        for index, (row, col) in enumerate(corners)
    ]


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
def place(scene: dict, outlines: str) -> tuple[dict, list[dict]]:
    import io

    import pandas as pd
    import rasterio

    from tanks import dataset

    with rasterio.open(ROOT / "scenes" / f"{scene['scene']}.tif") as source:
        image = source.read(1)
    tanks = pd.read_csv(io.StringIO(outlines))
    frame = load_frame(scene["scene"])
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
def cut_tiles(scene: dict, outlines: str, spot: dict) -> dict:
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
    labels = dataset.boxes(frame, tanks[tanks["diameter"] >= dataset.SMALLEST])
    tiles = dataset.cut(image, dataset.move(labels, shift, frame.pixel), EMPTY_SHARE, seed=0)
    target = ROOT / "tiles" / f"{scene['scene']}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        pixels=np.array([tile.pixels for tile in tiles], "uint8"),
        corners=np.array([(tile.row, tile.col) for tile in tiles], int).reshape(-1, 2),
        owner=np.repeat(np.arange(len(tiles)), [len(tile.boxes) for tile in tiles]),
        boxes=np.concatenate([tile.boxes for tile in tiles]) if tiles else np.empty((0, 4)),
    )
    volume.commit()
    return {
        "scene": scene["scene"],
        "port": scene["port"],
        "tiles": len(tiles),
        "boxes": sum(len(tile.boxes) for tile in tiles),
    }


@app.function(
    image=heavy, volumes={ROOT: volume}, gpu="A10G", cpu=6, memory=24576, timeout=4 * 3600
)
def train(name: str, scenes: list[dict], epochs: int, seed: int, rate: float) -> dict:
    import shutil

    from rfdetr import RFDETRMedium

    from tanks import dataset

    folder = Path("/tmp/tiles")
    for part, roles in {"train": ("train",), "valid": ("tune",)}.items():
        chosen = [scene["scene"] for scene in scenes if scene["role"] in roles]
        dataset.save([pair for scene in chosen for pair in load_tiles(scene)], folder / part)
    output = Path("/tmp/output")
    RFDETRMedium().train(
        dataset_dir=str(folder),
        output_dir=str(output),
        epochs=epochs,
        batch_size=16,
        grad_accum_steps=1,
        num_workers=6,
        seed=seed,
        lr=rate,
        lr_encoder=1.5 * rate,
        multi_scale=False,
        scale_jitter=False,
        aug_config=AUGMENTATION,
        early_stopping=True,
        early_stopping_patience=3,
        tensorboard=False,
        progress_bar=None,
    )
    target = ROOT / "models" / name
    target.mkdir(parents=True, exist_ok=True)
    for file in ("checkpoint_best_total.pth", "metrics.csv", "training_config.json"):
        if (output / file).exists():
            shutil.copy(output / file, target / file)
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
def find(name: str, scenes: list[str]) -> list[dict]:
    import numpy as np
    import rasterio
    import torch
    from rfdetr import RFDETRMedium

    from tanks import dataset, tiles

    model = RFDETRMedium(pretrain_weights=str(ROOT / "models" / name / "checkpoint_best_total.pth"))
    model = model.inference(compile=False, dtype=torch.float16)
    rows = []
    for scene in scenes:
        saved = ROOT / "finds" / name / f"{scene}.json"
        if saved.exists():
            rows += json.loads(saved.read_text())
            continue
        with rasterio.open(ROOT / "scenes" / f"{scene}.tif") as source:
            image = source.read(1)
        cut = dataset.cut(image, np.empty((0, 4)), 0, seed=0, everything=True)
        boxes, scores = [np.empty((0, 4))], [np.empty(0)]
        for start in range(0, len(cut), 64):
            batch = cut[start : start + 64]
            pixels = torch.from_numpy(np.stack([tile.pixels for tile in batch])).cuda()
            pictures = (pixels.float() / 255)[:, None].expand(-1, 3, -1, -1)
            answers = model.predict(pictures, threshold=0.1, include_source_image=False)
            for tile, answer in zip(batch, answers, strict=True):
                boxes.append(answer.xyxy + [tile.col, tile.row, tile.col, tile.row])
                scores.append(answer.confidence)
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        keep = tiles.merge(boxes, scores)
        keep = keep[dataset.stand_apart(boxes[keep], scores[keep])]
        finds = [
            {"scene": scene, **dict(zip(SIDES, box, strict=True)), "score": round(score, 4)}
            for box, score in zip(boxes[keep].round(1).tolist(), scores[keep].tolist(), strict=True)
        ]
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(finds))
        volume.commit()
        rows += finds
    return rows


@app.function(image=light, volumes={ROOT: volume}, cpu=4, memory=24576, timeout=1800)
def find_simply(scene: str) -> list[dict]:
    import rasterio
    from rasterio.enums import Resampling

    from tanks import baseline

    frame = load_frame(scene)
    with rasterio.open(ROOT / "scenes" / f"{scene}.tif") as source:
        half = (frame.size // 2, frame.size // 2)
        image = source.read(1, out_shape=half, resampling=Resampling.average)
    finds = baseline.search(image, 2 * frame.pixel)
    finds[["row", "col", "radius"]] *= 2
    return [{"scene": scene, **row} for row in finds.round(3).to_dict("records")]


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


@app.local_entrypoint()
def align():
    outlines = every_outline()
    chosen = [scene for scene in read("data/scenes.csv") if scene["role"] != "measure"]
    answers = sort_out(
        list(place.map(chosen, kwargs={"outlines": outlines}, return_exceptions=True))
    )
    answers.sort(key=lambda answer: answer[0]["scene"])
    write("data/places.csv", [spot for spot, _ in answers])
    write("data/visible.csv", [tank for _, seen in answers for tank in seen])


@app.local_entrypoint()
def tile():
    outlines = every_outline()
    spots = {spot["scene"]: spot for spot in read("data/places.csv")}
    jobs = [
        (scene, outlines, spots[scene["scene"]])
        for scene in read("data/scenes.csv")
        if scene["role"] in ("train", "tune") and scene["scene"] in spots
    ]
    rows = sort_out(list(cut_tiles.starmap(jobs, return_exceptions=True)))
    write("data/tiles.csv", sorted(rows, key=lambda row: row["scene"]))
    print(sum(row["tiles"] for row in rows), "tiles")


@app.local_entrypoint()
def learn(
    name: str,
    satellites: str = "ICEYE,Umbra",
    epochs: int = 10,
    seed: int = 0,
    rate: float = 1e-4,
):
    allowed = satellites.split(",")
    chosen = [
        scene
        for scene in read("data/scenes.csv")
        if scene["role"] == "tune" or (scene["role"] == "train" and scene["satellite"] in allowed)
    ]
    print(train.remote(name, chosen, epochs, seed, rate))


@app.local_entrypoint()
def search(name: str, role: str, only: str = ""):
    chosen = [
        scene["scene"]
        for scene in read("data/scenes.csv")
        if scene["role"] == role and re.search(only, scene["scene"])
    ]
    if name == "simple":
        answers = list(find_simply.map(chosen, return_exceptions=True))
    else:
        parts = [chosen[start::GPUS] for start in range(min(GPUS, len(chosen)))]
        answers = list(find.starmap([(name, part) for part in parts], return_exceptions=True))
    rows = [row for part in sort_out(answers) for row in part]
    write(f"cache/finds_{name}_{role}.csv", rows)
    print(len(rows), "boxes")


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
