"""Read wall height and roof level from the bright arcs of one tank."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter, uniform_filter1d
from scipy.signal import fftconvolve

PIXEL = 0.25
HALF_ANGLE = 60
BACKGROUND = 8.0
CLIP = (-1.0, 2.0)
SEARCH_UP = np.arange(-16.0, 16.1, 0.5)
SEARCH_SIDE = np.arange(-10.0, 10.1, 0.5)

STEP = 0.25
WALLS = np.arange(8.0, 32.01, 0.25)
HIGHEST = 34.0
LOWEST_ROOF = 0.5
RIM_GAP = 1.0
SHELL_INSET = 1.5
ROOF_RING = 0.55

GIRDER_DEPTH = 1.2
BASE_WEIGHT, GIRDER_WEIGHT, RIM_WEIGHT = 0.5, 0.35, 0.25
DRIFT_COST = 0.002
RIVAL_GAP = 2.0
SURE_WALL = 0.04
SURE_ROOF = 0.3
RIM_BAND = 2.5

DISK = 0.75
SURROUNDINGS = (1.2, 1.7)
SHADOW = 8.0
DARK_WEIGHT = 0.5
RESAMPLES = 200
SAME_PLACE = 4.0


class Placement(NamedTuple):
    up: float
    side: float
    strength: float


class Reach(NamedTuple):
    wider: float
    side: float
    up: float


MAPPED = Reach(1.0, 3.0, 6.0)
FOUND = Reach(3.0, 6.0, 8.0)


@dataclass(frozen=True)
class Reading:
    base: float
    side: float
    radius: float
    wall: float
    roof: float
    wall_margin: float
    roof_margin: float

    @property
    def shows_roof(self) -> bool:
        return self.roof_margin >= SURE_ROOF and self.wall - self.roof > RIM_BAND


def contrast(amplitude: np.ndarray, pixel: float = PIXEL) -> np.ndarray:
    level = np.log(gaussian_filter(amplitude.astype(float), PIXEL / pixel) + 1e-3)
    local = uniform_filter1d(level, round(BACKGROUND / pixel), axis=0)
    return np.clip(level - local, *CLIP)


def arc(
    picture: np.ndarray, radius: float, up, side, sign: int, pixel: float = PIXEL
) -> np.ndarray:
    angle = np.radians(np.arange(-HALF_ANGLE, HALF_ANGLE + 1, 3))
    middle = (picture.shape[0] - 1) / 2
    shift, across, phi = np.meshgrid(up, side, angle, indexing="ij")
    row = middle - (shift + sign * radius * np.cos(phi)) / pixel
    col = middle + (across + radius * np.sin(phi)) / pixel
    return map_coordinates(picture, [row, col], order=1, mode="nearest").mean(2)


def around(reach: float, step: float) -> np.ndarray:
    return np.arange(-reach, reach + step / 2, step)


def align(
    pictures: list[np.ndarray],
    radii: list[float],
    pixel: float = PIXEL,
    ups: np.ndarray = SEARCH_UP,
    sides: np.ndarray = SEARCH_SIDE,
) -> Placement:
    total = sum(
        arc(picture, radius, ups, sides, 1, pixel)
        for picture, radius in zip(pictures, radii, strict=True)
    )
    up, side = np.unravel_index(total.argmax(), total.shape)
    return Placement(float(ups[up]), float(sides[side]), float(total.max() / len(pictures)))


def hide(picture: np.ndarray, seen: np.ndarray, pixel: float = PIXEL) -> np.ndarray:
    far_from_edge = minimum_filter(seen.astype("uint8"), round(BACKGROUND / pixel) + 1)
    return np.where(far_from_edge > 0, picture, 0)


def band(radius: float, inner: float, outer: float) -> np.ndarray:
    reach = int(np.ceil(outer * radius))
    gap = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1]) / radius
    inside = (gap >= inner) & (gap <= outer)
    return inside / inside.sum()


def mean_over(values: np.ndarray, seen: np.ndarray, mask: np.ndarray) -> np.ndarray:
    share = fftconvolve(seen.astype(float), mask, mode="same")
    total = fftconvolve(values * seen, mask, mode="same")
    return np.where(share > 0.5, total / np.maximum(share, 0.5), np.nan)


def darkness(
    values: np.ndarray,
    seen: np.ndarray,
    radius: float,
    ups: np.ndarray,
    sides: np.ndarray,
    pixel: float = PIXEL,
) -> np.ndarray:
    outside = mean_over(values, seen, band(radius / pixel, *SURROUNDINGS))
    inside = mean_over(values, seen, band(radius / pixel, 0, DISK))
    middle = (values.shape[0] - 1) / 2
    at = np.meshgrid(middle - ups / pixel, middle + sides / pixel, indexing="ij")
    return map_coordinates(np.nan_to_num(outside - inside), at, order=1, mode="nearest")


def standardise(surfaces: np.ndarray) -> np.ndarray:
    above = surfaces - np.median(surfaces, (-2, -1), keepdims=True)
    return above / (1.4826 * np.median(np.abs(above), (-2, -1), keepdims=True) + 1e-9)


def reach_down(surfaces: np.ndarray, steps: int) -> np.ndarray:
    lowered = surfaces.copy()
    for step in range(1, steps + 1):
        below = lowered[..., step:, :]
        np.maximum(below, surfaces[..., :-step, :], out=below)
    return lowered


def vote(fronts: np.ndarray, darks: np.ndarray, weights: np.ndarray, step: float) -> np.ndarray:
    share = weights / weights.sum(-1, keepdims=True)
    ring, dark = (standardise(np.tensordot(share, tanks, 1)) for tanks in (fronts, darks))
    return ring + DARK_WEIGHT * reach_down(dark, round(SHADOW / step))


def peaks(surfaces: np.ndarray, ups: np.ndarray, sides: np.ndarray) -> tuple:
    flat = surfaces.reshape(len(surfaces), -1).argmax(1)
    rows, cols = np.unravel_index(flat, surfaces.shape[1:])
    return ups[rows], sides[cols]


def match(
    fronts: np.ndarray, darks: np.ndarray, radii: np.ndarray, ups: np.ndarray, sides: np.ndarray
) -> Placement:
    fronts, darks = standardise(fronts), standardise(darks)
    size, count, step = np.sqrt(radii), len(radii), float(ups[1] - ups[0])
    draws = np.random.default_rng(0).multinomial(count, np.full(count, 1 / count), RESAMPLES)
    up, side = peaks(vote(fronts, darks, size[None], step), ups, sides)
    ups_again, sides_again = peaks(vote(fronts, darks, draws * size, step), ups, sides)
    near = np.hypot(ups_again - up, sides_again - side) <= SAME_PLACE
    return Placement(float(up[0]), float(side[0]), float(near.mean()))


def lead(scores: np.ndarray, heights: np.ndarray, best: int) -> float:
    rivals = np.abs(heights - heights[best]) > RIVAL_GAP
    return float(scores[best] - scores[rivals].max()) if rivals.any() else float(scores[best])


def read(
    picture: np.ndarray,
    radius: float,
    layover: float,
    offset: tuple[float, float] = (0, 0),
    known_wall: float | None = None,
    reach: Reach = MAPPED,
) -> Reading:
    walls = WALLS if known_wall is None else np.array([known_wall])
    widths = around(reach.wider, 0.25) if known_wall is None else np.zeros(1)
    bases, sideways = around(reach.up, STEP), around(reach.side, 0.5)
    ups = np.arange(bases[0], bases[-1] + layover * HIGHEST + STEP, STEP)
    start = np.arange(len(bases))[:, None]
    girder = start + np.rint(layover * (walls - GIRDER_DEPTH) / STEP).astype(int)
    rim = start + np.rint(layover * walls / STEP).astype(int)
    drift = DRIFT_COST * bases[:, None, None] ** 2 + DRIFT_COST * sideways**2
    best, ladder = None, np.full(len(walls), -np.inf)
    for wider in widths:
        front, back = (
            arc(picture, radius + wider, offset[0] + ups, offset[1] + sideways, sign)
            for sign in (1, -1)
        )
        score = (
            BASE_WEIGHT * front[start]
            + GIRDER_WEIGHT * front[girder]
            + RIM_WEIGHT * back[rim]
            - drift
        )
        ladder = np.maximum(ladder, score.max((0, 2)))
        place = np.unravel_index(score.argmax(), score.shape)
        if best is None or score[place] > best[0]:
            best = (float(score[place]), wider, *place)
    _, wider, low, high, across = best
    wall = float(walls[high])
    side = offset[1] + sideways[across : across + 1]
    far = arc(picture, radius + wider - SHELL_INSET, offset[0] + ups, side, -1)[:, 0]
    levels = np.arange(LOWEST_ROOF, wall - RIM_GAP, 0.1)
    strength = np.interp(bases[low] + layover * levels, ups, far)
    top = int(strength.argmax())
    return Reading(
        base=float(bases[low]),
        side=float(sideways[across]),
        radius=float(radius + wider),
        wall=wall,
        roof=float(max(levels[top] - ROOF_RING, 0)),
        wall_margin=lead(ladder, walls, high),
        roof_margin=lead(strength, levels, top),
    )


def settle(readings: list[Reading]) -> tuple[float, float] | None:
    sure = [reading for reading in readings if reading.wall_margin >= SURE_WALL]
    if not sure:
        return None
    return (
        float(np.median([reading.radius for reading in sure])),
        float(np.median([reading.wall for reading in sure])),
    )


def volume(radius: float, height: float) -> float:
    return float(np.pi * (radius - SHELL_INSET) ** 2 * height)
