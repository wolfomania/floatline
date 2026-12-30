"""Levels from the ring reader alone, as results/levels_*.csv were made.

It reads wall, radius and roof of each tank from the image, so it needs only map positions.
The first pass gives the single-image readings. The second fixes radius and wall of each tank
to the median of its clear readings.

Usage: python -m study.gauge U14ZW3 data/europoort_tanks.csv levels.csv
"""

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from statistics import median

import numpy as np

from tanks import patches, rings

GUIDES = 40
MIN_SEEN = 0.9


def read(path: str) -> list[dict]:
    with open(path, newline="") as table:
        return list(csv.DictReader(table))


def write(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as table:
        writer = csv.DictWriter(table, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measure(scene: dict, tanks: list[dict], workers: int) -> list[dict]:
    lons, lats = ([float(tank[key]) for tank in tanks] for key in ("lon", "lat"))
    cuts = patches.cut(scene, lons, lats)
    amplitude = np.array([cut[0] for cut in cuts], "float16").astype("float32")
    layover = np.array([cut[1] for cut in cuts])
    del cuts
    seen = np.flatnonzero((amplitude > 0).mean((1, 2)) > MIN_SEEN)
    radius = np.array([float(tank["diameter"]) / 2 for tank in tanks])
    walls = [tank.get("settled_wall") for tank in tanks]
    reach = rings.FOUND if "score" in tanks[0] else rings.MAPPED
    with ProcessPoolExecutor(workers) as pool:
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


def settled(rows: list[dict], tanks: list[dict]) -> list[dict]:
    sizes = []
    for tank in tanks:
        sure = [
            row
            for row in rows
            if row["osm_id"] == tank["osm_id"] and row["wall_margin"] >= rings.SURE_WALL
        ]
        if sure:
            width, wall = (median(row[key] for row in sure) for key in ("radius", "wall"))
            sizes.append({**tank, "diameter": 2 * width, "settled_wall": wall})
    return sizes


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", help="pattern of the images to read")
    parser.add_argument("tanks", help="table of tanks with osm_id, lon, lat and diameter")
    parser.add_argument("output", help="name of the tables to write, ending in .csv")
    parser.add_argument("--scenes", default="data/scenes.csv")
    parser.add_argument("--workers", type=int, default=4)
    chosen = parser.parse_args(arguments)
    scenes = [s for s in read(chosen.scenes) if re.search(chosen.only, s["scene"])]
    wanted = read(chosen.tanks)
    for name in ("single", "settled"):
        rows = [row for scene in scenes for row in measure(scene, wanted, chosen.workers)]
        print(name, len(scenes), "images,", len(rows), "readings")
        write(chosen.output.replace(".csv", f"_{name}.csv"), rows)
        wanted = settled(rows, wanted)


if __name__ == "__main__":
    main()
