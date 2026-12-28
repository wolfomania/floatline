"""Cut tiles of new images, leaving out those that may show a tank no outline lists."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from tanks import dataset, finder, fuse, relabel, score
from tanks.frame import Frame
from tanks.rings import Placement
from tanks.tiles import TILE

SURE_BOX = 0.3


def unlisted(finds: pd.DataFrame, listed: pd.DataFrame) -> np.ndarray:
    """Centres (col, row) of the confident boxes that stand on no listed outline."""
    boxes = finds.loc[finds["score"] >= SURE_BOX, fuse.SIDES].to_numpy(float)
    row, col, _ = dataset.base(boxes)
    places = listed[["row", "col"]].to_numpy(float)
    reach = listed["radius"].to_numpy(float)
    on = score.within(places, reach, np.column_stack([row, col]))
    return (boxes[~on, :2] + boxes[~on, 2:]) / 2


def clear(tiles: list[dataset.Tile], centres: np.ndarray) -> list[dataset.Tile]:
    def holds(tile: dataset.Tile) -> bool:
        inside = centres - [tile.col, tile.row]
        return bool(((inside >= 0) & (inside < TILE)).all(axis=1).any())

    return [tile for tile in tiles if not holds(tile)]


def save(tiles: list[dataset.Tile], target: Path, labels: str) -> None:
    boxes = [tile.boxes for tile in tiles]
    np.savez_compressed(
        target,
        pixels=np.array([tile.pixels for tile in tiles], "uint8"),
        corners=np.array([(tile.row, tile.col) for tile in tiles], int).reshape(-1, 2),
        owner=np.repeat(np.arange(len(tiles)), [len(found) for found in boxes]),
        boxes=np.concatenate(boxes) if tiles else np.empty((0, 4)),
        labels=labels,
    )


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder of the label tables")
    parser.add_argument("--scenes", type=Path, required=True, help="folder of redrawn images")
    parser.add_argument("--finds", type=Path, nargs=3, required=True, help="finds of three runs")
    parser.add_argument("--out", type=Path, required=True, help="folder of the tiles")
    parser.add_argument("--labels", required=True, help="label commit stored in each file")
    parser.add_argument("names", type=Path, help="file with one image name per line")
    options = parser.parse_args(arguments)

    options.out.mkdir(parents=True, exist_ok=True)
    mean = options.out / "finds_mean.csv"
    fuse.write(options.finds, mean)
    finds = pd.read_csv(mean)
    read = ("places", "frames", "visible", "tanks", "unmapped", "label_errors", "scenes")
    places, frames, visible, mapped, unmapped, errors, scenes = (
        pd.read_csv(options.data / f"{name}.csv") for name in read
    )
    spots, frames = places.set_index("scene"), frames.set_index("scene")
    ports = scenes.set_index("scene")["port"]
    tanks = pd.concat([mapped, unmapped], ignore_index=True)
    tanks = tanks[tanks["diameter"] >= dataset.SMALLEST]
    tanks = tanks[~tanks["osm_id"].isin(relabel.duplicates(options.data))]
    records = errors.to_dict("records")
    for name in options.names.read_text().split():
        frame = Frame(**frames.loc[name, list(Frame.__dataclass_fields__)].to_dict())
        shift = Placement(*(float(spots.at[name, key]) for key in Placement._fields))
        chosen = tanks[~tanks["osm_id"].isin(dataset.rejected(records, name))]
        labels = dataset.move(dataset.boxes(frame, chosen), shift, frame.pixel)
        with rasterio.open(options.scenes / f"{name}.tif") as source:
            image = source.read(1)
        tiles = dataset.cut(image, labels, finder.CUT_EMPTY_SHARE, seed=0)
        centres = unlisted(finds[finds["scene"] == name], visible[visible["scene"] == name])
        kept = clear(tiles, centres)
        save(kept, options.out / f"{name}.npz", options.labels)
        print(
            json.dumps(
                {
                    "scene": name,
                    "port": ports[name],
                    "unlisted": len(centres),
                    "tiles_before": len(tiles),
                    "tiles": len(kept),
                    "boxes_before": sum(len(tile.boxes) for tile in tiles),
                    "boxes": sum(len(tile.boxes) for tile in kept),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
