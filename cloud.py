"""Heavy steps on Modal: redraw the radar images, train the finder, run it on whole ports."""

import csv
import json
import re
import urllib.request
from pathlib import Path

import modal

ROOT = Path("/work")
app = modal.App("tank-fill")
volume = modal.Volume.from_name("tank-fill", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "numpy>=2.2", "pandas>=2.2", "rasterio>=1.4", "scipy>=1.15", "pillow>=11"
)
light = base.add_local_python_source("tanks")


@app.function(
    image=light,
    volumes={ROOT: volume},
    cpu=2,
    memory=12288,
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
    local = Path("/tmp") / target.name
    urllib.request.urlretrieve(scene["url"], local)
    box = tuple(float(scene[side]) for side in ("west", "south", "east", "north"))
    frame = render(str(local), box, Ground(box), target)
    local.unlink()
    result = {"scene": scene["scene"], **frame.as_dict()}
    note.write_text(json.dumps(result))
    volume.commit()
    return result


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
