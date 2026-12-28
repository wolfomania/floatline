"""Train the final finder on one GPU: the base recipe on all images of the released weights.

The tiles are the output of cloud.py::tile. To fetch them and train on your own GPU:

    uv run modal volume get floatline tiles_v3
    uv run --with "rfdetr[train,augment]==1.14.1" kaggle/train.py --tiles tiles_v3 --out weights

On Kaggle, upload the tiles as a dataset, put your user name in kaggle/kernel-metadata.json and run
kaggle kernels push -p kaggle. That run trains seed 0.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY = "https://github.com/wolfomania/floatline"
COMMIT = "501e50b5e35e7cf3b19139506db5f0d66086d305"
REQUIREMENTS = ["rfdetr[train,augment]==1.14.1", "rasterio"]
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
CLONE = Path("/tmp/floatline")
SCRATCH = Path("/tmp/finder")
SATELLITES = ["ICEYE", "Umbra"]
EPOCHS = 10
RATE = 1e-4
WORKERS = 2
KEPT = ("checkpoint_best_total.pth", "metrics.csv", "training_config.json")


def read_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0, help="the released weights are 0, 1, 2")
    parser.add_argument("--tiles", type=Path, help="folder of the .npz tiles")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    return parser.parse_args(arguments)


def repository() -> Path:
    """The repository around this file, or a fresh clone with the packages on Kaggle."""
    around = Path(__file__).resolve().parents[1]
    if (around / "tanks").is_dir():
        return around
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *REQUIREMENTS], check=True)
    subprocess.run(["git", "clone", "-q", REPOSITORY, str(CLONE)], check=True)
    subprocess.run(["git", "-C", str(CLONE), "checkout", "-q", COMMIT], check=True)
    return CLONE


def table(code: Path, name: str) -> list[dict]:
    with (code / "data" / f"{name}.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def training_images(code: Path) -> dict[str, list[str]]:
    """All aligned training images that data/tiles.csv lists, and the validation image."""
    sys.path.insert(0, str(code))
    from tanks import dataset, finder

    placed = dataset.usable(table(code, "scenes"), table(code, "places"))
    chosen = finder.choose(placed, SATELLITES)
    listed = {row["scene"] for row in table(code, "tiles")}
    return {part: [name for name in names if name in listed] for part, names in chosen.items()}


def find_tiles() -> Path:
    found = sorted(INPUT.rglob("*.npz"))
    if not found:
        raise SystemExit(f"no tiles under {INPUT}; give --tiles")
    return found[0].parent


def check_tiles(folder: Path, chosen: dict[str, list[str]]) -> None:
    names = [name for part in chosen.values() for name in part]
    missing = [name for name in names if not (folder / f"{name}.npz").exists()]
    if missing:
        raise SystemExit(f"no tiles in {folder} for {', '.join(missing)}")


def main() -> None:
    options = read_arguments()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    code = repository()
    chosen = training_images(code)
    tiles = options.tiles or find_tiles()
    check_tiles(tiles, chosen)
    from tanks import finder

    shutil.rmtree(SCRATCH, ignore_errors=True)
    output = finder.train(tiles, chosen, SCRATCH, EPOCHS, options.seed, RATE, WORKERS)
    target = options.out / f"final_s{options.seed}"
    target.mkdir(parents=True, exist_ok=True)
    for name in KEPT:
        shutil.copy(output / name, target / name)
    print("weights in", target / KEPT[0])


if __name__ == "__main__":
    main()
