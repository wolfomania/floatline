"""Train one model of experiments/last_runs.csv on your own GPU.

The tiles are the output of cloud.py::tile. Fetch them and train:

    uv run modal volume get floatline tiles_v5
    uv run --with "rfdetr[train,augment]==1.14.1" python kaggle/train.py FINAL_s0_all \
        --tiles tiles_v5 --out weights
"""

import argparse
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tanks import finder, folds, last


def read_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", help="a model such as FINAL_s0_all")
    parser.add_argument("--tiles", type=Path, required=True, help="folder of the .npz tiles")
    parser.add_argument("--out", type=Path, required=True, help="folder of the weights")
    return parser.parse_args(arguments)


def model_of(name: str) -> dict:
    models = {model.name: model for model in last.models(every=True)}
    if name not in models:
        raise SystemExit(f"no model {name}; known: {', '.join(models)}")
    return asdict(models[name])


def check_tiles(folder: Path, images: list[str]) -> None:
    missing = [name for name in images if not (folder / f"{name}.npz").exists()]
    if missing:
        raise SystemExit(f"no tiles in {folder} for {', '.join(missing)}")


def main() -> None:
    options = read_arguments()
    model = model_of(options.name)
    images, _ = folds.images(model["group"])
    check_tiles(options.tiles, images)
    with tempfile.TemporaryDirectory() as scratch:
        output = finder.train(
            options.tiles,
            images,
            Path(scratch),
            model["epochs"],
            model["seed"],
            model["rate"],
            schedule=model["schedule"],
        )
        options.out.mkdir(parents=True, exist_ok=True)
        shutil.copy(
            output / f"epoch_{model['epochs'] - 1}.pth", options.out / f"{options.name}.pth"
        )
    print("weights in", options.out / f"{options.name}.pth")


if __name__ == "__main__":
    main()
