"""Train the tank finder and run it over a whole image."""

import csv
import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tanks import dataset, tiles
from tanks.dataset import Tile

SCENES = Path(__file__).resolve().parents[1] / "data/scenes.csv"
BATCH = 64
AUGMENTATION = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.15, "contrast_limit": 0.2, "p": 0.5},
    "GaussianBlur": {"blur_limit": (3, 7), "p": 0.3},
}
SIZES = {"medium": "RFDETRMedium", "large": "RFDETRLarge"}
RESOLUTION_STEP = 32
CUT_EMPTY_SHARE = 0.5
SCHEDULES = ("constant", "cosine")
LAST_RATE_SHARE = 0.05
AVERAGED = "module.model."
SAME_BOX = 0.5
FLOOR = 0.1
KNEE = 80


@dataclass(frozen=True)
class Recipe:
    augmentation: dict = field(default_factory=lambda: deepcopy(AUGMENTATION))
    multi_scale: bool = False
    scale_jitter: bool = False
    freeze_encoder: bool = False
    size: str = "medium"
    resolution: int | None = None
    batch_size: int = 16
    grad_accum_steps: int = 1
    empty_share: float | None = None
    iceye_share: float | None = None
    iceye_only: bool = False
    umbra_slope: float | None = None
    even_ports: bool = False
    epoch_tiles: int | None = None

    def __post_init__(self):
        if self.size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}, not {self.size}")
        if self.resolution is not None and self.resolution % RESOLUTION_STEP:
            raise ValueError(f"resolution must be a multiple of {RESOLUTION_STEP}")
        if self.empty_share is not None and not 0 <= self.empty_share <= CUT_EMPTY_SHARE:
            raise ValueError(
                f"the saved tiles allow an empty_share from 0 to {CUT_EMPTY_SHARE}; "
                "cut the tiles again for more"
            )
        if self.iceye_share is not None and not 0 <= self.iceye_share <= 1:
            raise ValueError(f"iceye_share must be from 0 to 1, not {self.iceye_share}")
        if self.iceye_only and self.iceye_share is not None:
            raise ValueError("give iceye_only or iceye_share, not both")
        if self.umbra_slope is not None and not 0 < self.umbra_slope <= 1:
            raise ValueError(f"umbra_slope must be above 0 and at most 1, not {self.umbra_slope}")
        if self.even_ports and (self.iceye_only or self.iceye_share is not None):
            raise ValueError("even_ports goes without iceye_only and iceye_share")
        if self.epoch_tiles is not None and not self.even_ports:
            raise ValueError("epoch_tiles needs even_ports")


def read_recipe(text: str) -> Recipe:
    if not text:
        return Recipe()
    if not text.lstrip().startswith("{"):
        text = Path(text).read_text()
    return Recipe(**json.loads(text))


def thin(pairs: list, share: float, seed: int) -> list:
    empty = [index for index, (_, tile) in enumerate(pairs) if not len(tile.boxes)]
    wanted = min(round(share * (len(pairs) - len(empty))), len(empty))
    dropped = np.random.default_rng(seed).choice(empty, len(empty) - wanted, replace=False)
    gone = set(dropped.tolist())
    return [pair for index, pair in enumerate(pairs) if index not in gone]


def flatten(pixels: np.ndarray, slope: float) -> np.ndarray:
    """Draw the levels above the knee closer to it and keep the others."""
    levels = np.arange(256.0)
    levels = np.where(levels > KNEE, KNEE + slope * (levels - KNEE), levels)
    return levels.round().astype("uint8")[pixels]


def load(
    path: Path, empty_share: float | None = None, seed: int = 0, umbra_slope: float | None = None
) -> list[tuple[str, Tile]]:
    with np.load(path) as saved:
        pixels, corners, owner, boxes = (saved[k] for k in ("pixels", "corners", "owner", "boxes"))
    if umbra_slope is not None and not path.stem.startswith("ICEYE_"):
        pixels = flatten(pixels, umbra_slope)
    pairs = [
        (path.stem, Tile(int(row), int(col), pixels[index], boxes[owner == index]))
        for index, (row, col) in enumerate(corners)
    ]
    return pairs if empty_share is None else thin(pairs, empty_share, seed)


def read_ports(path: Path = SCENES) -> dict[str, str]:
    with path.open(newline="") as source:
        return {row["scene"]: row["port"] for row in csv.DictReader(source)}


def draw_evenly(groups: list[list[int]], wanted: int, rng: np.random.Generator) -> list[int]:
    """Take as equal a number from each group as its size allows."""
    taken, left = [], wanted
    for place, group in enumerate(sorted(groups, key=len)):
        count = min(len(group), left // (len(groups) - place))
        taken += rng.choice(group, count, replace=False).tolist()
        left -= count
    return taken


def repeat(indexes: list[int], wanted: int, rng: np.random.Generator) -> list[int]:
    """Take whole rounds of the indexes and a random rest."""
    rounds, rest = divmod(wanted, len(indexes))
    return indexes * rounds + rng.choice(indexes, rest, replace=False).tolist()


def balance(
    pairs: list,
    share: float | None,
    ports: dict[str, str],
    seed: int,
    even_ports: bool = False,
    epoch_tiles: int | None = None,
) -> list:
    """Keep the number of tiles and give ICEYE the wanted share of them.

    With even_ports each ICEYE tile is taken once and the other satellites' ports share the rest.
    """
    iceye, umbra = [], {}
    for index, (scene, _) in enumerate(pairs):
        if scene.startswith("ICEYE_"):
            iceye.append(index)
        else:
            umbra.setdefault(ports[scene], []).append(index)
    total = len(pairs) if epoch_tiles is None else epoch_tiles
    wanted = len(iceye) if even_ports else round(share * total)
    others = total - wanted
    if (wanted and not iceye) or others < 0 or (others and not umbra):
        raise ValueError("balancing needs training tiles from both satellites")
    rng = np.random.default_rng(seed)
    groups = [umbra[port] for port in sorted(umbra)]
    drawn = []
    if even_ports and others:
        each, rest = divmod(others, len(groups))
        extra = set(rng.choice(len(groups), rest, replace=False).tolist())
        for place, group in enumerate(groups):
            drawn += repeat(group, each + (place in extra), rng)
    elif others:
        rounds, rest = divmod(others, len(pairs) - len(iceye))
        drawn = [index for group in groups for index in group] * rounds
        drawn += draw_evenly(groups, rest, rng)
    drawn += repeat(iceye, wanted, rng) if wanted else []
    seen, chosen = {}, []
    for index in sorted(drawn):
        scene, tile = pairs[index]
        copy = seen.get(index, 0)
        seen[index] = copy + 1
        chosen.append((f"{scene}_copy{copy}" if copy else scene, tile))
    return chosen


def build(recipe: Recipe, **settings):
    import rfdetr

    if recipe.resolution is not None:
        settings["resolution"] = recipe.resolution
    return getattr(rfdetr, SIZES[recipe.size])(**settings)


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
    recipe: Recipe | None = None,
    ports: dict[str, str] | None = None,
    weights: Path | None = None,
    schedule: str | None = None,
) -> Path:
    """Without a schedule, stop early on the validation images and keep the best epoch.

    With one, train all epochs and keep the averaged weights of each; validation images are
    then not needed.
    """
    if schedule not in (None, *SCHEDULES):
        raise ValueError(f"schedule must be one of {SCHEDULES}, not {schedule}")
    recipe = recipe or Recipe()
    for part, names in chosen.items():
        if schedule and not names:
            continue
        share = recipe.empty_share if part == "train" else None
        if part == "train" and recipe.iceye_only:
            names = [name for name in names if name.startswith("ICEYE_")]
        slope = recipe.umbra_slope if part == "train" else None
        pairs = [
            pair
            for name in names
            for pair in load(source / f"{name}.npz", share, umbra_slope=slope)
        ]
        if part == "train" and (recipe.iceye_share is not None or recipe.even_ports):
            even, count = recipe.even_ports, recipe.epoch_tiles
            share = recipe.iceye_share
            pairs = balance(pairs, share, ports or read_ports(), seed, even, count)
        dataset.save(pairs, folder / "tiles" / part)
        if part == "train" and schedule and not chosen["valid"]:
            dataset.save(pairs[: recipe.batch_size], folder / "tiles" / "valid")
    output = folder / "output"
    settings = {"freeze_encoder": True} if recipe.freeze_encoder else {}
    if weights is not None:
        settings["pretrain_weights"] = str(weights)
    build(recipe, **settings).train(
        dataset_dir=str(folder / "tiles"),
        output_dir=str(output),
        epochs=epochs,
        batch_size=recipe.batch_size,
        grad_accum_steps=recipe.grad_accum_steps,
        num_workers=workers,
        seed=seed,
        lr=rate,
        lr_encoder=1.5 * rate,
        multi_scale=recipe.multi_scale,
        scale_jitter=recipe.scale_jitter,
        aug_config=recipe.augmentation,
        tensorboard=False,
        progress_bar=None,
        **stopping(schedule, epochs),
    )
    if schedule:
        keep_epochs(output)
    return output


def stopping(schedule: str | None, epochs: int) -> dict:
    """The training settings that say when to stop and how the rate falls."""
    if schedule is None:
        return {"early_stopping": True, "early_stopping_patience": 3}
    settings = {"early_stopping": False, "checkpoint_interval": 1, "eval_interval": epochs}
    if schedule == "cosine":
        settings["lr_scheduler"] = "cosine"
        settings["lr_scheduler_kwargs"] = {"min_factor": LAST_RATE_SHARE}
    return settings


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


def open_model(weights: Path, recipe: Recipe | None = None):
    import torch

    model = build(recipe or Recipe(), pretrain_weights=str(weights))
    return model.inference(compile=False, dtype=torch.float16)


def average_views(seen, mirrored, width: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, scores = seen.xyxy.astype(float), seen.confidence.astype(float)
    others = mirrored.xyxy.astype(float)[:, [2, 1, 0, 3]] * [-1, 1, -1, 1] + [width, 0, width, 0]
    other_scores = mirrored.confidence.astype(float)
    merged, halved = boxes.copy(), scores / 2
    free = np.ones(len(others), bool)
    for index in np.argsort(-scores, kind="stable"):
        if not free.any():
            break
        overlap = np.where(free, tiles.iou(boxes[index], others), 0)
        best = int(np.argmax(overlap))
        if overlap[best] >= SAME_BOX:
            merged[index] = (boxes[index] + others[best]) / 2
            halved[index] = (scores[index] + other_scores[best]) / 2
            free[best] = False
    return (
        np.concatenate([merged, others[free]]),
        np.concatenate([halved, other_scores[free] / 2]),
    )


def answers(
    model, pictures, flip: bool, floor: float = FLOOR
) -> list[tuple[np.ndarray, np.ndarray]]:
    def look(views):
        return model.predict(views, threshold=floor, include_source_image=False)

    seen = look(pictures)
    if not flip:
        return [(answer.xyxy, answer.confidence) for answer in seen]
    width = pictures.shape[-1]
    mirrored = look(pictures.flip(-1))
    return [average_views(a, b, width) for a, b in zip(seen, mirrored, strict=True)]


def find(
    model, image: np.ndarray, flip: bool = False, floor: float = FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    cut = dataset.cut(image, np.empty((0, 4)), 0, seed=0, everything=True)
    boxes, scores = [np.empty((0, 4))], [np.empty(0)]
    for start in range(0, len(cut), BATCH):
        batch = cut[start : start + BATCH]
        pixels = torch.from_numpy(np.stack([tile.pixels for tile in batch])).cuda()
        pictures = (pixels.float() / 255)[:, None].expand(-1, 3, -1, -1)
        for tile, (found, sure) in zip(batch, answers(model, pictures, flip, floor), strict=True):
            boxes.append(found + [tile.col, tile.row, tile.col, tile.row])
            scores.append(sure)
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
