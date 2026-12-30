"""Search one radar image for tanks with the trained model."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import rasterio

from tanks import finder
from tanks.frame import Frame
from tanks.render import render
from tanks.terrain import Ground

SCENES = Path(__file__).resolve().parents[1] / "data/scenes.csv"
FINDER_CUTOFF = 0.5
SIDES = ("west", "south", "east", "north")
COLUMNS = ("scene", "left", "top", "right", "bottom", "score", "lon", "lat", "radius")


def read_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m tanks.search", description=__doc__)
    parser.add_argument("scene", help="a scene of data/scenes.csv, or the URL of an ICEYE GRD")
    parser.add_argument("--box", type=float, nargs=4, metavar=SIDES, help="area, for a URL")
    parser.add_argument("--weights", type=Path, required=True, help="the .pth file of the model")
    parser.add_argument("--out", type=Path, required=True, help="table of boxes to write")
    parser.add_argument("--score", type=float, default=FINDER_CUTOFF, help="lowest score written")
    return parser.parse_args(arguments)


def locate(name: str, box: list[float] | None) -> tuple[str, str, tuple]:
    """The scene name, address and area of a listed scene or of a URL with its corners."""
    if "://" in name:
        if not box:
            raise SystemExit("give --box west south east north with a URL")
        return Path(name).stem, name, tuple(box)
    with SCENES.open(newline="") as source:
        for scene in csv.DictReader(source):
            if scene["scene"] == name:
                return name, scene["url"], tuple(box or (float(scene[side]) for side in SIDES))
    raise SystemExit(f"{name} is not in data/scenes.csv")


def redraw(url: str, box: tuple) -> tuple[np.ndarray, Frame]:
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "image.tif"
        frame = render(f"/vsicurl/{url}", box, Ground(box), target)
        with rasterio.open(target) as source:
            return source.read(1), frame


def table(scene: str, frame: Frame, boxes: np.ndarray, scores: np.ndarray) -> list[dict]:
    """One row per box, best first, with place and radius in metres of the foot of the tank."""
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    col = (boxes[:, 0] + boxes[:, 2]) / 2
    radius = (boxes[:, 2] - boxes[:, 0]) / 2
    row = boxes[:, 3] - radius
    lon, lat = frame.to_world(row, col)
    metres = (radius * frame.pixel).round(1).tolist()
    return [
        {**line, "lon": round(float(east), 6), "lat": round(float(north), 6), "radius": size}
        for line, east, north, size in zip(
            finder.rows(scene, boxes, scores), lon, lat, metres, strict=True
        )
    ]


def main(arguments: list[str] | None = None) -> None:
    options = read_arguments(arguments)
    scene, url, box = locate(options.scene, options.box)
    if not options.weights.is_file():
        raise SystemExit(f"no file {options.weights}")
    image, frame = redraw(url, box)
    boxes, scores = finder.find(finder.open_model(options.weights), image)
    kept = scores >= options.score
    rows = table(scene, frame, boxes[kept], scores[kept])
    with options.out.open("w", newline="") as target:
        writer = csv.DictWriter(target, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "boxes in", options.out)


if __name__ == "__main__":
    main()
