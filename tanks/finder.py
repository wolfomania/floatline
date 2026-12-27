"""Train the tank finder and run it over a whole image."""

from pathlib import Path

import numpy as np

from tanks import dataset, tiles
from tanks.dataset import Tile

BATCH = 64
AUGMENTATION = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.15, "contrast_limit": 0.2, "p": 0.5},
    "GaussianBlur": {"blur_limit": (3, 7), "p": 0.3},
}


def load(path: Path) -> list[tuple[str, Tile]]:
    with np.load(path) as saved:
        pixels, corners, owner, boxes = (saved[k] for k in ("pixels", "corners", "owner", "boxes"))
    return [
        (path.stem, Tile(int(row), int(col), pixels[index], boxes[owner == index]))
        for index, (row, col) in enumerate(corners)
    ]


def choose(scenes: list[dict], satellites: list[str]) -> dict[str, list[str]]:
    return {
        "train": [
            scene["scene"]
            for scene in scenes
            if scene["role"] == "train" and scene["satellite"] in satellites
        ],
        "valid": [scene["scene"] for scene in scenes if scene["role"] == "tune"],
    }


def train(
    source: Path,
    chosen: dict[str, list[str]],
    folder: Path,
    epochs: int = 10,
    seed: int = 0,
    rate: float = 1e-4,
    workers: int = 6,
) -> Path:
    from rfdetr import RFDETRMedium

    for part, names in chosen.items():
        pairs = [pair for name in names for pair in load(source / f"{name}.npz")]
        dataset.save(pairs, folder / "tiles" / part)
    output = folder / "output"
    RFDETRMedium().train(
        dataset_dir=str(folder / "tiles"),
        output_dir=str(output),
        epochs=epochs,
        batch_size=16,
        grad_accum_steps=1,
        num_workers=workers,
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
    return output


def open_model(weights: Path):
    import torch
    from rfdetr import RFDETRMedium

    model = RFDETRMedium(pretrain_weights=str(weights))
    return model.inference(compile=False, dtype=torch.float16)


def find(model, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch

    cut = dataset.cut(image, np.empty((0, 4)), 0, seed=0, everything=True)
    boxes, scores = [np.empty((0, 4))], [np.empty(0)]
    for start in range(0, len(cut), BATCH):
        batch = cut[start : start + BATCH]
        pixels = torch.from_numpy(np.stack([tile.pixels for tile in batch])).cuda()
        pictures = (pixels.float() / 255)[:, None].expand(-1, 3, -1, -1)
        answers = model.predict(pictures, threshold=0.1, include_source_image=False)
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
