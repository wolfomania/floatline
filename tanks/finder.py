"""Train the tank finder for a fixed number of epochs and run it over a whole image."""

from pathlib import Path

import numpy as np

from tanks import dataset, tiles
from tanks.dataset import Tile

BATCH = 64
TRAIN_BATCH = 16
AUGMENTATION = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.15, "contrast_limit": 0.2, "p": 0.5},
    "GaussianBlur": {"blur_limit": (3, 7), "p": 0.3},
}
SCHEDULES = ("constant", "cosine")
LAST_RATE_SHARE = 0.05
AVERAGED = "module.model."
FLOOR = 0.05


def load(path: Path) -> list[tuple[str, Tile]]:
    with np.load(path) as saved:
        pixels, corners, owner, boxes = (saved[k] for k in ("pixels", "corners", "owner", "boxes"))
    return [
        (path.stem, Tile(int(row), int(col), pixels[index], boxes[owner == index]))
        for index, (row, col) in enumerate(corners)
    ]


def build(**settings):
    import rfdetr

    return rfdetr.RFDETRMedium(**settings)


def train(
    source: Path,
    images: list[str],
    folder: Path,
    epochs: int,
    seed: int = 0,
    rate: float = 1e-4,
    workers: int = 6,
    schedule: str = "constant",
) -> Path:
    """Train all epochs and keep the averaged weights of each as output/epoch_N.pth."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, not {schedule}")
    pairs = [pair for name in images for pair in load(source / f"{name}.npz")]
    dataset.save(pairs, folder / "tiles" / "train")
    # the library asks for validation tiles; no epoch is chosen with them
    dataset.save(pairs[:TRAIN_BATCH], folder / "tiles" / "valid")
    falling = {"lr_scheduler": "cosine", "lr_scheduler_kwargs": {"min_factor": LAST_RATE_SHARE}}
    output = folder / "output"
    build().train(
        dataset_dir=str(folder / "tiles"),
        output_dir=str(output),
        epochs=epochs,
        batch_size=TRAIN_BATCH,
        grad_accum_steps=1,
        num_workers=workers,
        seed=seed,
        lr=rate,
        lr_encoder=1.5 * rate,
        multi_scale=False,
        scale_jitter=False,
        aug_config=AUGMENTATION,
        tensorboard=False,
        progress_bar=None,
        early_stopping=False,
        checkpoint_interval=1,
        eval_interval=epochs,
        **(falling if schedule == "cosine" else {}),
    )
    keep_epochs(output)
    return output


def keep_epochs(output: Path) -> None:
    """Turn each checkpoint of an epoch into a file of its averaged weights alone."""
    import torch

    def read(path: Path) -> dict:
        return torch.load(path, map_location="cpu", weights_only=False)

    last = read(output / "last_ema.pth")
    names = ("args", "model_name", "model_config", "rfdetr_version")
    note = {name: last[name] for name in names if name in last}
    for path in sorted(output.glob("checkpoint_*.ckpt")):
        states = read(path)["callbacks"].values()
        (averaged,) = [
            s["average_model_state_dict"] for s in states if "average_model_state_dict" in s
        ]
        model = {
            key.removeprefix(AVERAGED): value
            for key, value in averaged.items()
            if key.startswith(AVERAGED)
        }
        torch.save({**note, "model": model}, output / f"epoch_{path.stem.split('_')[1]}.pth")
        path.unlink()
    for path in output.glob("checkpoint_best_*.pth"):
        path.unlink()


def open_model(weights: Path):
    import torch

    return build(pretrain_weights=str(weights)).inference(compile=False, dtype=torch.float16)


def find(model, image: np.ndarray, floor: float = FLOOR) -> tuple[np.ndarray, np.ndarray]:
    import torch

    cut = dataset.cut(image, np.empty((0, 4)), 0, seed=0, everything=True)
    boxes, scores = [np.empty((0, 4))], [np.empty(0)]
    for start in range(0, len(cut), BATCH):
        batch = cut[start : start + BATCH]
        pixels = torch.from_numpy(np.stack([tile.pixels for tile in batch])).cuda()
        pictures = (pixels.float() / 255)[:, None].expand(-1, 3, -1, -1)
        answers = model.predict(pictures, threshold=floor, include_source_image=False)
        for tile, answer in zip(batch, answers, strict=True):
            boxes.append(answer.xyxy + [tile.col, tile.row, tile.col, tile.row])
            scores.append(answer.confidence)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    keep = tiles.merge(boxes, scores)
    keep = keep[dataset.stand_apart(boxes[keep], scores[keep])]
    return boxes[keep], scores[keep]


def rows(scene: str, boxes: np.ndarray, scores: np.ndarray) -> list[dict]:
    sides = ("left", "top", "right", "bottom")
    return [
        {"scene": scene, **dict(zip(sides, box, strict=True)), "score": round(score, 4)}
        for box, score in zip(boxes.round(1).tolist(), scores.tolist(), strict=True)
    ]
