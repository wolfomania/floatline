"""Open or closed roof from one radar image, for tanks without an aerial photo.

One ResNet-18 looks at a crop of each tank. The crop is placed by the ring reader of
tanks/rings.py. The weights are not part of the repository; they belong at weights/roof.pth.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtri
from scipy.stats import rankdata

from tanks import patches, rings

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "roof.pth"
CHIP_HEIGHT, CHIP_WIDTH = 196, 112
HALF_WIDTH, HALF_HEIGHT = 1.4, 2.45
CENTRE = patches.SIZE // 2
BASE_REACH, SIDE_REACH, HIGHEST_WALL = 8.0, 5.0, 32.0
GUIDES, CANDIDATES = 40, 60
MIN_SEEN = 0.9
GREY_CENTRE, GREY_SPREAD = 110.0, 45.0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BATCH = 64


def read(scene: dict, tanks: pd.DataFrame, weights: Path = WEIGHTS) -> pd.DataFrame:
    """Score and roof type of each tank (osm_id, lon, lat, radius in metres) in one image.

    A score above 0 means an open roof. A tank the image does not show is "unclear", and so is
    every tank when the image shows none that could place the map on it.
    """
    logits = network(weights)
    values = np.full(len(tanks), np.nan)
    offset = shift_of(scene, tanks)
    if offset is not None:
        shown, chips, sizes = _crops(scene, tanks, offset)
        if shown:
            values[shown] = logits(np.stack(chips), scalars(*np.array(sizes).T))
    top = np.where(np.isnan(values), "unclear", np.where(values > 0, "open", "closed"))
    return pd.DataFrame({"osm_id": tanks["osm_id"].to_numpy(), "score": values, "top": top})


def _crops(scene: dict, tanks: pd.DataFrame, offset) -> tuple[list, list, list]:
    """Rows of the tanks that the image shows, with the crop, radius, wall and layover of each."""
    radius = tanks["radius"].to_numpy(float)

    def width(index: int, layover: float) -> int:
        up = abs(offset[0]) + BASE_REACH + layover * HIGHEST_WALL / 2 + HALF_HEIGHT * radius[index]
        side = abs(offset[1]) + SIDE_REACH + HALF_WIDTH * radius[index]
        half = max(CENTRE, int(np.ceil((max(up, side) + 2) / patches.PIXEL)))
        return 2 * half + 1

    cuts = patches.cut(scene, tanks["lon"].tolist(), tanks["lat"].tolist(), width)
    shown, chips, sizes = [], [], []
    for index, (amplitude, layover, *_) in enumerate(cuts):
        amplitude = amplitude.astype("float16").astype("float32")
        if (_middle(amplitude) > 0).mean() <= MIN_SEEN:
            continue
        reading = ring_reading(amplitude, radius[index], layover, offset)
        shown.append(index)
        chips.append(crop(amplitude, reading, layover, offset))
        sizes.append((reading.radius, reading.wall, layover))
    return shown, chips, sizes


def shift_of(scene: dict, tanks: pd.DataFrame) -> tuple[float, float] | None:
    """The image shift of data/places.csv, or the one that fits the rings of the widest tanks.

    None when the image shows none of these tanks.
    """
    places = pd.read_csv(ROOT / "data" / "places.csv").set_index("scene")
    if scene["scene"] in places.index:
        return float(places["up"][scene["scene"]]), float(places["side"][scene["scene"]])
    widest = tanks.nlargest(CANDIDATES, "radius")
    cuts = patches.cut(scene, widest["lon"].tolist(), widest["lat"].tolist())
    guides = [
        (rings.contrast(amplitude), radius)
        for (amplitude, *_), radius in zip(cuts, widest["radius"], strict=True)
        if (amplitude > 0).mean() > MIN_SEEN
    ][:GUIDES]
    if not guides:
        return None
    place = rings.align(*map(list, zip(*guides, strict=True)))
    return place.up, place.side


def _middle(amplitude: np.ndarray) -> np.ndarray:
    middle = (amplitude.shape[0] - 1) // 2
    window = slice(middle - CENTRE, middle + CENTRE + 1)
    return amplitude[window, window]


def ring_reading(amplitude: np.ndarray, radius: float, layover: float, offset) -> rings.Reading:
    """Read the rings, and read again with radius and wall fixed when the wall is clear."""
    picture = rings.contrast(_middle(amplitude))
    reading = rings.read(picture, radius, layover, offset)
    sure = rings.settle([reading])
    return rings.read(picture, sure[0], layover, offset, sure[1]) if sure else reading


def crop(amplitude: np.ndarray, reading: rings.Reading, layover: float, offset) -> np.ndarray:
    """Grey crop around the middle of the wall, scaled with the radius."""
    step = 2 * HALF_WIDTH * reading.radius / CHIP_WIDTH
    smooth = gaussian_filter(amplitude, max(step / patches.PIXEL / 2.5, 0.6))
    up = offset[0] + reading.base + layover * reading.wall / 2
    up = up + (CHIP_HEIGHT / 2 - 0.5 - np.arange(CHIP_HEIGHT)) * step
    side = offset[1] + reading.side + (np.arange(CHIP_WIDTH) - CHIP_WIDTH / 2 + 0.5) * step
    up, side = np.meshgrid(up, side, indexing="ij")
    middle = (amplitude.shape[0] - 1) / 2
    at = [middle - up / patches.PIXEL, middle + side / patches.PIXEL]
    values = map_coordinates(smooth, at, order=1, cval=0)
    inner = _middle(amplitude)[::4, ::4]
    scaled = (np.log2(values / np.median(inner[inner > 0]) + 0.125) + 3) / 8 * 255
    return np.where(values > 0, np.clip(scaled, 1, 255), 0).astype("uint8")


def matched(chip: np.ndarray) -> np.ndarray:
    """Map the grey values of one crop by rank to one normal distribution."""
    out = np.zeros_like(chip)
    seen = chip > 0
    if seen.any():
        share = (rankdata(chip[seen]) - 0.5) / seen.sum()
        out[seen] = np.clip(np.rint(GREY_CENTRE + GREY_SPREAD * ndtri(share)), 1, 255)
    return out


def scalars(radius, wall, layover) -> np.ndarray:
    """The sizes of a tank that the model sees beside its crop."""
    radius, wall, layover = (np.asarray(v, float) for v in (radius, wall, layover))
    sizes = [wall / radius, layover, layover * wall / radius, radius / 20, wall / 20]
    return np.stack(sizes, 1).astype("float32")


def network(weights: Path) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The model as a function of crops and sizes, the mean of each crop and its mirror image."""
    if not weights.is_file():
        raise FileNotFoundError(f"the weights of the roof model are missing: {weights}")
    import torch
    import torchvision

    state = torch.load(weights, map_location="cpu", weights_only=True)
    body = torchvision.models.resnet18()
    body.fc = torch.nn.Identity()
    head = torch.nn.Linear(state["head"]["weight"].shape[1], 1)
    body.load_state_dict(state["body"])
    head.load_state_dict(state["head"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    body, head = body.to(device).eval(), head.to(device).eval()
    mean = torch.tensor(MEAN, device=device)[:, None, None]
    std = torch.tensor(STD, device=device)[:, None, None]

    def logits(chips: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        pictures = torch.from_numpy(np.stack([matched(chip) for chip in chips]))
        extras = torch.from_numpy(sizes)
        scores = []
        with torch.no_grad():
            for start in range(0, len(chips), BATCH):
                picture = pictures[start : start + BATCH].to(device)
                picture = (picture[:, None].float() / 255 - mean) / std
                extra = extras[start : start + BATCH].to(device)
                both = [
                    head(torch.cat([body(view), extra], 1))[:, 0]
                    for view in (picture, picture.flip(-1))
                ]
                scores.append(((both[0] + both[1]) / 2).cpu())
        return torch.cat(scores).numpy()

    return logits
