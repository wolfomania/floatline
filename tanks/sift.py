"""Copy saved tiles without the boxes of small tanks and the boxes mostly without picture."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tanks import dataset, relabel
from tanks.frame import Frame
from tanks.rings import Placement
from tanks.tiles import area, clip

DATA = Path(__file__).resolve().parents[1] / "data"
CLOSE = 0.01


def outlines(data: Path = DATA) -> pd.DataFrame:
    tables = [pd.read_csv(data / f"{name}.csv") for name in ("tanks", "unmapped")]
    return pd.concat(tables, ignore_index=True)


def labelled(data: Path, scene: str, tanks: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The boxes the image was labelled with and the diameters of their tanks."""
    note = pd.read_csv(data / "frames.csv").set_index("scene").loc[scene]
    frame = Frame(**{**note.to_dict(), "size": int(note["size"])})
    spot = pd.read_csv(data / "places.csv").set_index("scene").loc[scene]
    shift = Placement(*(float(spot[name]) for name in Placement._fields))
    errors = pd.read_csv(data / "label_errors.csv").to_dict("records")
    gone = dataset.rejected(errors, scene) | relabel.duplicates(data)
    tanks = tanks[(tanks["diameter"] >= dataset.SMALLEST) & ~tanks["osm_id"].isin(gone)]
    boxes = dataset.move(dataset.boxes(frame, tanks), shift, frame.pixel)
    return boxes, tanks["diameter"].to_numpy()


def diameters(saved: np.ndarray, boxes: np.ndarray, sizes: np.ndarray, corner) -> np.ndarray:
    """The diameter of the tank of each saved box of the tile at corner."""
    row, col = corner
    inside, kept = clip(boxes - [col, row, col, row])
    flat = area(inside) > 0
    inside, sizes = inside[flat], sizes[kept][flat]
    if not len(saved):
        return np.empty(0)
    gaps = np.abs(saved[:, None] - inside[None]).max(axis=2)
    if not len(inside) or gaps.min(axis=1).max() > CLOSE:
        raise ValueError(f"a box of the tile at {row}, {col} has no tank; were the labels changed?")
    return sizes[gaps.argmin(axis=1)]


def sift(source: Path, target: Path, boxes: np.ndarray, sizes: np.ndarray) -> tuple[int, int]:
    with np.load(source) as saved:
        content = {name: saved[name] for name in saved.files}
    keep = np.ones(len(content["boxes"]), bool)
    for index, corner in enumerate(content["corners"]):
        mine = content["owner"] == index
        found = content["boxes"][mine]
        large = diameters(found, boxes, sizes, corner) >= dataset.LEARNED
        keep[mine] = large & dataset.filled(content["pixels"][index], found)
    content |= {name: content[name][keep] for name in ("owner", "boxes")}
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **content)
    return len(keep), int(keep.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--prefix", default="UMBRA_", help="which tile files to copy")
    options = parser.parse_args()
    tanks = outlines()
    for path in sorted(options.source.glob(f"{options.prefix}*.npz")):
        before, after = sift(path, options.target / path.name, *labelled(DATA, path.stem, tanks))
        print(path.stem, before, "->", after, "boxes", flush=True)


if __name__ == "__main__":
    main()
