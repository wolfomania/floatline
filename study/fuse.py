"""Average the finds of runs that searched the same images."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tanks.finder import SAME_BOX

SIDES = ["left", "top", "right", "bottom"]
ROLES = ("train", "tune", "check")
CELL = 64.0


def overlap(first, second) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    one = (first[2] - first[0]) * (first[3] - first[1])
    other = (second[2] - second[0]) * (second[3] - second[1])
    return shared / (one + other - shared)


def span(low: float, high: float, cell: float) -> range:
    return range(int(low // cell), int(high // cell) + 1)


def group(boxes: list, seeds: list, order: list, cell: float) -> list[list[int]]:
    grid, groups, anchors, taken = {}, [], [], []
    for index in order:
        box = boxes[index]
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        half_width, half_height = (box[2] - box[0]) / 2, (box[3] - box[1]) / 2
        best, most = -1, 0.0
        for column in span(x - half_width, x + half_width, cell):
            for row in span(y - half_height, y + half_height, cell):
                for near in grid.get((column, row), ()):
                    if seeds[index] in taken[near]:
                        continue
                    share = overlap(box, anchors[near])
                    if share >= SAME_BOX and (share > most or (share == most and near < best)):
                        best, most = near, share
        if best < 0:
            grid.setdefault((int(x // cell), int(y // cell)), []).append(len(groups))
            groups.append([index])
            anchors.append(box)
            taken.append({seeds[index]})
        else:
            groups[best].append(index)
            taken[best].add(seeds[index])
    return groups


def fuse(found: list[np.ndarray], cell: float = CELL) -> tuple[np.ndarray, np.ndarray]:
    every = np.concatenate(found)
    if not len(every):
        return np.empty((0, 4)), np.empty(0)
    boxes, scores = every[:, :4], every[:, 4]
    seeds = np.repeat(np.arange(len(found)), [len(one) for one in found])
    order = np.argsort(-scores, kind="stable")
    groups = group(boxes.tolist(), seeds.tolist(), order.tolist(), cell)
    members = np.concatenate(groups)
    starts = np.cumsum([0, *map(len, groups[:-1])])
    weights = scores[members]
    total = np.add.reduceat(weights, starts)
    mean = np.add.reduceat(boxes[members] * weights[:, None], starts) / total[:, None]
    return mean, total / len(found)


def read(path: Path) -> dict[str, np.ndarray]:
    finds = pd.read_csv(path, dtype={"scene": "category"})
    return {
        scene: rows[[*SIDES, "score"]].to_numpy(float)
        for scene, rows in finds.groupby("scene", observed=True, sort=False)
    }


def write(sources: list[Path], target: Path) -> int:
    runs = [read(source) for source in sources]
    scenes = list(dict.fromkeys(scene for run in runs for scene in run))
    with target.open("w") as output:
        output.write(",".join(["scene", *SIDES, "score"]) + "\n")
        for scene in scenes:
            boxes, scores = fuse([run.get(scene, np.empty((0, 5))) for run in runs])
            order = np.argsort(-scores, kind="stable")
            table = pd.DataFrame(boxes[order].round(1), columns=SIDES)
            table.insert(0, "scene", scene)
            table["score"] = scores[order].round(4)
            table.to_csv(output, header=False, index=False)
    return len(scenes)


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="folder of the finds")
    parser.add_argument("--runs", nargs=3, required=True, help="three run names, as in finds_*")
    parser.add_argument("--name", required=True, help="run name of the average")
    parser.add_argument("--halves", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--roles", nargs="+", default=list(ROLES))
    options = parser.parse_args(arguments)
    if options.name in options.runs:
        parser.error("--name must differ from --runs")

    def path(run: str, half: int, role: str) -> Path:
        return options.cache / f"finds_{run}_fold{half}_{role}.csv"

    for half in options.halves:
        for role in options.roles:
            target = path(options.name, half, role)
            scenes = write([path(run, half, role) for run in options.runs], target)
            print(target.name, scenes, "scenes", flush=True)


if __name__ == "__main__":
    main()
