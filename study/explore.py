"""Describe the training data and the tanks the held-out models miss."""

import argparse
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from study import figures, held, pictures, scoring
from study.report import labelled
from tanks import dataset, score, tiles
from tanks.render import PIXEL

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("train", "tune", "check")
LABELS = "f6cf8a4"
RUN = {"volume_name": "mean3", "settings": {"score_threshold": 0.05}, "halves": [0, 1]}
SIZE_EDGES = [20, 25, 30, 40, 60, np.inf]
HIDDEN_SAMPLES = 15
SAMPLED_TILES = 60
PATCH = 16
FLAT_BAND = (80, 100)
MIN_PATCHES = 100
UMBRA_SLOPE = 0.6
KNEE = 80
TILES_BYTES = 700_000
PICTURE_BYTES = 500_000
QUALITIES = range(85, 25, -5)
SHRINK = 0.9


def flatten(pixels: np.ndarray, slope: float) -> np.ndarray:
    """Draw the levels above the knee closer to it and keep the others."""
    levels = np.arange(256.0)
    levels = np.where(levels > KNEE, KNEE + slope * (levels - KNEE), levels)
    return levels.round().astype("uint8")[pixels]


def allowed(scenes: pd.DataFrame) -> pd.DataFrame:
    return scenes[scenes["role"].isin(ROLES)].reset_index(drop=True)


def of_scenes(table: pd.DataFrame, scenes: pd.DataFrame) -> pd.DataFrame:
    return table[table["scene"].isin(scenes["scene"])].reset_index(drop=True)


def load(labels: str = LABELS) -> dict[str, pd.DataFrame]:
    """Every table cut down to the images whose role may be looked at."""
    data = ROOT / "data"
    listed = allowed(pd.read_csv(data / "scenes.csv"))
    places, visible = labelled(labels)
    places = of_scenes(places, listed)
    extra = pd.read_csv(data / "unmapped.csv")
    outlines = pd.concat([pd.read_csv(data / "tanks.csv"), extra], ignore_index=True)
    scenes = listed[listed["scene"].isin(places["scene"])].reset_index(drop=True)
    frames = of_scenes(pd.read_csv(data / "frames.csv"), scenes)
    frames = frames.assign(incidence=incidence(frames["layover"]))
    return {
        "scenes": scenes.merge(frames[["scene", "layover", "incidence", "size"]], on="scene").merge(
            places[["scene", "area_km2", "up", "side", "strength"]], on="scene"
        ),
        "places": places,
        "visible": of_scenes(visible, scenes),
        "outlines": outlines.drop_duplicates("osm_id"),
        "rejected": of_scenes(pd.read_csv(data / "label_errors.csv"), scenes),
    }


def incidence(layover) -> np.ndarray:
    """Degrees from the vertical, from the ground shift per metre of height."""
    return np.degrees(np.arctan2(1, np.asarray(layover, float)))


def gaps(rows: np.ndarray, cols: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wall-to-wall distance to the nearest other tank, and the closest centres in radius sums."""
    edge, ratio = np.full(len(rows), np.inf), np.full(len(rows), np.inf)
    if len(rows) < 2:
        return edge, ratio
    points = np.column_stack([rows, cols])
    tree = cKDTree(points)
    for index, near in enumerate(tree.query_ball_point(points, radii + radii.max() + 400)):
        others = np.array([n for n in near if n != index], int)
        if not len(others):
            continue
        distance = np.hypot(*(points[others] - points[index]).T)
        total = radii[others] + radii[index]
        edge[index] = (distance - total).min()
        ratio[index] = (distance / total).min()
    return edge, ratio


def hidden_shares(boxes: np.ndarray, rows: np.ndarray, cols: np.ndarray, radii: np.ndarray):
    """Share of each footprint under the box of a tank farther from the satellite."""
    step = np.linspace(-1, 1, HIDDEN_SAMPLES)
    across, down = np.meshgrid(step, step)
    disc = across**2 + down**2 <= 1
    across, down = across[disc], down[disc]
    shares = np.zeros(len(rows))
    for index in range(len(rows)):
        x = cols[index] + radii[index] * across
        y = rows[index] + radii[index] * down
        near = np.flatnonzero(
            (rows > rows[index] + 0.5 * radii[index])
            & (boxes[:, 0] < x.max())
            & (boxes[:, 2] > x.min())
            & (boxes[:, 1] < y.max())
        )
        covered = np.zeros(len(x), bool)
        for other in near:
            left, top, right, bottom = boxes[other]
            covered |= (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
        shares[index] = covered.mean()
    return shares


def full_boxes(tanks: pd.DataFrame) -> np.ndarray:
    row, col, radius = (tanks[k].to_numpy(float) for k in ("row", "col", "radius"))
    lift = tanks["lift"].to_numpy(float)
    return np.column_stack([col - radius, row - radius - lift, col + radius, row + radius])


def tank_table(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per tank and image, with its size, height, neighbours and port."""
    outlines = data["outlines"].set_index("osm_id")
    scenes = data["scenes"].set_index("scene")
    tanks = data["visible"].copy()
    diameter = outlines.loc[tanks["osm_id"], "diameter"].to_numpy(float)
    height = outlines.loc[tanks["osm_id"], "height"].to_numpy(float)
    tanks["diameter"] = diameter
    tanks["height"] = tiles.typical_height(diameter, height)
    tanks["lift"] = tanks["height"] * scenes.loc[tanks["scene"], "layover"].to_numpy() / PIXEL
    for key in ("port", "role", "satellite", "mode", "incidence", "up", "side"):
        tanks[key] = scenes.loc[tanks["scene"], key].to_numpy()
    rejected = pd.MultiIndex.from_frame(data["rejected"][["scene", "osm_id"]])
    tanks["rejected"] = pd.MultiIndex.from_frame(tanks[["scene", "osm_id"]]).isin(rejected)
    tanks["mapped"] = ~tanks["osm_id"].str.startswith("new")
    for name in ("gap_m", "ratio", "hidden"):
        tanks[name] = np.nan
    labelled_tank = ~tanks["rejected"] & (tanks["diameter"] >= dataset.SMALLEST)
    for _, image in tanks[labelled_tank].groupby("scene"):
        row, col, radius = (image[k].to_numpy(float) for k in ("row", "col", "radius"))
        edge, ratio = gaps(row, col, radius)
        tanks.loc[image.index, "gap_m"] = edge * PIXEL
        tanks.loc[image.index, "ratio"] = ratio
        tanks.loc[image.index, "hidden"] = hidden_shares(full_boxes(image), row, col, radius)
    return tanks


def tile_members(boxes: np.ndarray, corners: np.ndarray) -> list[tuple[int, int, bool]]:
    """Which saved tiles label which box, and whether the tile edge cuts it."""
    found = []
    for number, (row, col) in enumerate(corners):
        moved = boxes - [col, row, col, row]
        inside, kept = tiles.clip(moved)
        for index, box in zip(np.flatnonzero(kept), inside, strict=True):
            if tiles.area(box[None])[0] > 0:
                found.append((int(index), number, bool((box != moved[index]).any())))
    return found


def sampled(pixels: np.ndarray) -> np.ndarray:
    return pixels[:: max(1, len(pixels) // SAMPLED_TILES)]


def brightness(pixels: np.ndarray) -> dict[str, float]:
    """Grey levels of about 60 evenly spaced tiles, counting only pixels with data."""
    stack = sampled(pixels)
    seen = stack[stack > 0]
    count, side = len(stack), stack.shape[1] // PATCH
    patches = stack[:, : side * PATCH, : side * PATCH].reshape(count, side, PATCH, side, PATCH)
    patches = patches.swapaxes(2, 3).reshape(-1, PATCH, PATCH)
    patches = patches[patches.min((1, 2)) > 1].astype("float32")
    mean, spread = patches.mean((1, 2)), patches.std((1, 2))
    flat = spread[(mean >= FLAT_BAND[0]) & (mean < FLAT_BAND[1])]
    levels = np.percentile(seen, [50, 75, 95])
    return {
        "median": float(levels[0]),
        "p75": float(levels[1]),
        "p95": float(levels[2]),
        "floor": 100 * float((seen == 1).mean()),
        "tile_std": float(np.median([tile[tile > 0].std() for tile in stack if tile.any()])),
        "flat_spread": float(np.percentile(flat, 10)) if len(flat) >= MIN_PATCHES else np.nan,
    }


def tank_looks(pixels: np.ndarray, box: np.ndarray, radius: float) -> dict[str, float]:
    """Grey levels on the tank and in a ring of ground around its box."""
    left, top, right, bottom = box
    pad = max(10.0, radius)
    y0, y1 = int(max(top - pad, 0)), int(min(bottom + pad, pixels.shape[0]))
    x0, x1 = int(max(left - pad, 0)), int(min(right + pad, pixels.shape[1]))
    part = pixels[y0:y1, x0:x1].astype(float)
    y, x = np.mgrid[y0:y1, x0:x1]
    inside = (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
    on, around = part[inside & (part > 0)], part[~inside & (part > 0)]
    if not len(on) or not len(around):
        return {"tank_level": np.nan, "contrast": np.nan, "edge": np.nan}
    return {
        "tank_level": float(on.mean()),
        "contrast": float(on.mean() - around.mean()),
        "edge": float(np.percentile(on, 95) - np.percentile(around, 50)),
    }


def held_out(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ICEYE training images and the joined finds of the three-seed average."""
    scenes = data["scenes"]
    places = data["places"]
    chosen = scenes[(scenes["role"] == "train") & (scenes["satellite"] == "ICEYE")]["scene"]
    places = places[places["scene"].isin(chosen)].reset_index(drop=True)
    return places, held.joined(RUN, places, data["visible"])


def outcomes(places, visible, finds, budgets=(20, 50, 100)):
    """For each counted tank the score of its box, and the wrong boxes with their cut-offs."""
    tanks, wrong = [], []
    for scene in places["scene"]:
        here = visible[visible["scene"] == scene]
        found = finds[finds["scene"] == scene].reset_index(drop=True)
        row, col, radius = dataset.base(found[scoring.BOXES].to_numpy(float))
        found = found.assign(row=row, col=col, radius=radius)
        taken = scoring.pairs(here, found)
        scores = np.full(len(here), np.nan)
        scores[taken >= 0] = found["score"].to_numpy()[taken[taken >= 0]]
        counted = here["counts"].to_numpy(bool)
        tanks.append(here.loc[counted, ["scene", "osm_id"]].assign(score=scores[counted]))
        wrong.append(found.drop(index=taken[taken >= 0]))
    tanks, wrong = pd.concat(tanks, ignore_index=True), pd.concat(wrong, ignore_index=True)
    area = places["area_km2"].sum()
    limits = {b: score.cut_off(wrong["score"].to_numpy(), area, b) for b in budgets}
    for budget, limit in limits.items():
        tanks[f"found_{budget}"] = tanks["score"] > limit
    return tanks, wrong, limits


BLUE = "#2a78d6"
SATELLITES = {"ICEYE": figures.ORANGE, "Umbra": BLUE}
CROP = 200
CELL = 300
CAPTION = 20
MISSED = [
    ("covered", "Chittagong", "w910471808"),
    ("covered", "Mailiao", "w206822826"),
    ("covered", "Los Angeles", "w408501875"),
    ("faint", "Los Angeles", "w441377493"),
    ("faint", "McMurdo", "w181187266"),
    ("dotted roof", "Los Angeles", "w408513976"),
    ("dotted roof", "Los Angeles", "w408512339"),
    ("doubtful outline", "Mailiao", "w206822955"),
    ("doubtful outline", "Los Angeles", "w408342879"),
    ("no visible reason", "Berlin", "w343122899"),
]


def read_tiles(folder: Path, scene: str) -> dict[str, np.ndarray]:
    with np.load(folder / f"{scene}.npz") as saved:
        return {key: saved[key] for key in ("pixels", "corners", "owner", "boxes")}


def image_table(folder: Path, scenes: pd.DataFrame) -> pd.DataFrame:
    """Tiles, boxes and grey levels of every training and validation image."""
    rows = []
    for scene in scenes[scenes["role"].isin(["train", "tune"])].itertuples():
        saved = read_tiles(folder, scene.scene)
        count = np.bincount(saved["owner"], minlength=len(saved["corners"]))
        boxes = saved["boxes"]
        toned = {}
        if scene.satellite == "Umbra":
            flattened = brightness(flatten(sampled(saved["pixels"]), UMBRA_SLOPE))
            toned = {f"toned_{key}": value for key, value in flattened.items()}
        rows.append(
            {
                "scene": scene.scene,
                "port": scene.port,
                "role": scene.role,
                "satellite": scene.satellite,
                "mode": scene.mode,
                "tiles": len(count),
                "empty": int((count == 0).sum()),
                "boxes": len(boxes),
                "cut": int(((boxes <= 0) | (boxes >= tiles.TILE)).any(1).sum()),
                **brightness(saved["pixels"]),
                **toned,
            }
        )
    return pd.DataFrame(rows)


def mosaic(folder: Path, scene: str, row: float, col: float, side: int) -> np.ndarray:
    """A square around a point, put together from the saved tiles that cover it."""
    saved = read_tiles(folder, scene)
    out = np.zeros((side, side), "uint8")
    top, left = int(row - side / 2), int(col - side / 2)
    for pixels, (y, x) in zip(saved["pixels"], saved["corners"], strict=True):
        a, b = max(top, y), min(top + side, y + tiles.TILE)
        c, d = max(left, x), min(left + side, x + tiles.TILE)
        if a < b and c < d:
            out[a - top : b - top, c - left : d - left] = pixels[a - y : b - y, c - x : d - x]
    return out


def crop(folder: Path, scene: str, box, colour: str, text: str) -> Image.Image:
    left, top, right, bottom = box
    side = int(max(CROP, 1.25 * (bottom - top), 1.25 * (right - left)))
    row, col = (top + bottom) / 2, (left + right) / 2
    picture = Image.fromarray(mosaic(folder, scene, row, col, side)).convert("RGB")
    zoom = CELL / side
    picture = picture.resize((CELL, CELL), Image.Resampling.BICUBIC)
    x, y = col - side / 2, row - side / 2
    sides = [(left - x) * zoom, (top - y) * zoom, (right - x) * zoom, (bottom - y) * zoom]
    ImageDraw.Draw(picture).rectangle(sides, outline=colour, width=2)
    cell = Image.new("RGB", (CELL, CELL + CAPTION), "white")
    cell.paste(picture, (0, 0))
    ImageDraw.Draw(cell).text((4, CELL + 4), text, fill=figures.INK)
    return cell


def save_under(picture: Image.Image, path: Path, limit: int) -> None:
    """Lower the quality, then the size, until the file fits."""
    while True:
        for quality in QUALITIES:
            buffer = io.BytesIO()
            picture.save(buffer, "WEBP", quality=quality, method=6)
            if buffer.tell() <= limit:
                path.write_bytes(buffer.getvalue())
                return
        size = (round(picture.width * SHRINK), round(picture.height * SHRINK))
        picture = picture.resize(size, Image.Resampling.LANCZOS)


def grid(cells: list[Image.Image], columns: int, path: Path, limit: int = PICTURE_BYTES) -> None:
    width, height = cells[0].size
    rows = -(-len(cells) // columns)
    sheet = Image.new("RGB", (columns * (width + 4), rows * (height + 4)), "white")
    for index, cell in enumerate(cells):
        sheet.paste(cell, (index % columns * (width + 4), index // columns * (height + 4)))
    save_under(sheet, path, limit)


def panels(count: int, height: float, width: float = 7.0):
    figures.style()
    return plt.subplots(1, count, figsize=(width, height), layout="constrained")


def draw_balance(
    tanks: pd.DataFrame, images: pd.DataFrame, views: pd.DataFrame, path: Path
) -> None:
    train = images[images["role"] == "train"]
    counted = tanks[(tanks["role"] == "train") & tanks["counts"]]
    parts = {
        "counted tanks": counted.groupby(["port", "satellite"]).size(),
        "labelled boxes on tiles": train.groupby(["port", "satellite"])["boxes"].sum(),
    }
    order = parts["labelled boxes on tiles"].sort_values(ascending=False).head(12).index
    figure, axes = panels(3, 3.6, width=10.0)
    names = [port for port, _ in order]
    for axis, (title, values) in zip(axes[:2], parts.items(), strict=True):
        shown = values.reindex(order).fillna(0)
        axis.barh(names, shown, color=[SATELLITES[satellite] for _, satellite in order])
        axis.invert_yaxis()
        axis.set_xlabel(title)
    handles = [Patch(color=colour, label=name) for name, colour in SATELLITES.items()]
    axes[1].legend(handles=handles, loc="lower right")
    axes[1].set_yticklabels([])
    axes[0].set_title("12 training ports with most boxes", fontsize=9)
    for satellite, colour in SATELLITES.items():
        shown = views[views["satellite"] == satellite]["views"]
        axes[2].hist(shown, np.arange(0.5, 42.5, 2), color=colour, alpha=0.8)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("tiles per epoch that show one tank")
    axes[2].set_ylabel("distinct tanks")
    pictures.save(figure, path)


def draw_sizes(tanks: pd.DataFrame, path: Path) -> None:
    labelled_tank = tanks[
        (tanks["role"] == "train") & ~tanks["rejected"] & (tanks["diameter"] >= dataset.SMALLEST)
    ]
    figure, axes = panels(2, 2.8)
    edges = np.arange(8, 104, 4)
    for axis, (satellite, colour) in zip(axes, SATELLITES.items(), strict=True):
        chosen = labelled_tank[labelled_tank["satellite"] == satellite]
        axis.hist(chosen["diameter"].clip(upper=edges[-1] - 1), edges, color=colour)
        axis.axvline(dataset.COUNTED, color=figures.INK, lw=1, ls="--")
        axis.set_title(f"{satellite}: {len(chosen):,} boxes")
        axis.set_xlabel("diameter, m (2 px per m); last bar: 96 m and up", fontsize=8)
    axes[0].set_ylabel("boxes (tank in one image)")
    pictures.save(figure, path)


def draw_imaging(scenes: pd.DataFrame, images: pd.DataFrame, path: Path) -> None:
    joined = images.merge(scenes[["scene", "incidence"]], on="scene")
    joined = joined[joined["role"] == "train"]
    figure, axes = panels(3, 2.8)
    columns = {
        "incidence": "incidence angle, degrees",
        "p95": "95th percentile grey level",
        "tile_std": "standard deviation within a tile",
    }
    for axis, (column, title) in zip(axes, columns.items(), strict=True):
        values = joined[column].dropna()
        edges = np.linspace(values.min(), values.max() + 1e-6, 12)
        stacks = [joined[joined["satellite"] == name][column].dropna() for name in SATELLITES]
        colours, names = list(SATELLITES.values()), list(SATELLITES)
        axis.hist(stacks, edges, stacked=True, color=colours, label=names)
        axis.set_xlabel(title, fontsize=8)
    axes[0].set_ylabel("training images")
    axes[0].legend(fontsize=8)
    pictures.save(figure, path)


def draw_tiles(folder: Path, images: pd.DataFrame, path: Path) -> None:
    """A tile at model input size from the image with most boxes of each satellite and mode."""
    cells = []
    train = images[images["role"] == "train"]
    for (satellite, mode), group in train.groupby(["satellite", "mode"]):
        scene = group.sort_values("boxes", ascending=False).iloc[0]
        saved = read_tiles(folder, scene["scene"])
        count = np.bincount(saved["owner"], minlength=len(saved["corners"]))
        full = np.flatnonzero((saved["pixels"] > 0).mean((1, 2)) > 0.99)
        full = full[count[full] > 0]
        chosen = full[np.argsort(count[full], kind="stable")[len(full) // 2]]
        cell = Image.new("RGB", (tiles.TILE, tiles.TILE + CAPTION), "white")
        cell.paste(Image.fromarray(saved["pixels"][chosen]).convert("RGB"), (0, 0))
        name = f"{satellite} {mode}, {scene['port']}, 576 px = 288 m"
        ImageDraw.Draw(cell).text((4, tiles.TILE + 4), name, fill=figures.INK)
        cells.append(cell)
    grid(cells, 3, path, TILES_BYTES)


def typical_tile(folder: Path, images: pd.DataFrame, satellite: str) -> np.ndarray:
    """A full tile with a few counted-size tanks from the image of middle bright level."""
    chosen = images[(images["role"] == "train") & (images["satellite"] == satellite)]
    order = (chosen["p95"] - chosen["p95"].median()).abs().sort_values(kind="stable").index
    for scene in chosen.loc[order, "scene"]:
        saved = read_tiles(folder, scene)
        pixels, boxes = saved["pixels"], saved["boxes"]
        whole = ((boxes > 0) & (boxes < tiles.TILE)).all(1)
        wide = boxes[:, 2] - boxes[:, 0] >= dataset.COUNTED / PIXEL
        count = np.bincount(saved["owner"][whole & wide], minlength=len(pixels))
        few = np.flatnonzero(((pixels > 0).mean((1, 2)) > 0.99) & (count >= 3) & (count <= 8))
        if len(few):
            target = brightness(pixels)["p95"]
            gaps = [abs(np.percentile(pixels[i][pixels[i] > 0], 95) - target) for i in few]
            return pixels[few[int(np.argmin(gaps))]]
    raise ValueError(f"no {satellite} tile with a few tanks")


def draw_toned(folder: Path, images: pd.DataFrame, path: Path) -> None:
    iceye = typical_tile(folder, images, "ICEYE")
    umbra = typical_tile(folder, images, "Umbra")
    shown = {
        "ICEYE": (iceye, SATELLITES["ICEYE"]),
        "Umbra": (umbra, BLUE),
        f"Umbra, umbra_slope {UMBRA_SLOPE}": (flatten(umbra, UMBRA_SLOPE), BLUE),
    }
    figures.style()
    figure, axes = plt.subplots(
        2, 3, figsize=(10, 5.4), layout="constrained", height_ratios=[2.4, 1]
    )
    bins = np.arange(0, 257, 4)
    shares = [np.histogram(tile[tile > 0], bins, density=True)[0] for tile, _ in shown.values()]
    top = 1.05 * max(share.max() for share in shares)
    for column, (title, (tile, colour)) in enumerate(shown.items()):
        axes[0, column].imshow(tile, cmap="gray", vmin=0, vmax=255)
        axes[0, column].set_title(title, fontsize=9)
        axes[0, column].axis("off")
        axes[1, column].hist(tile[tile > 0], bins, density=True, color=colour)
        axes[1, column].set(xlim=(0, 255), ylim=(0, top), xlabel="grey level, 0-255")
    axes[1, 0].set_ylabel("share per level")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=pictures.DPI)
    plt.close(figure)
    save_under(Image.open(buffer).convert("RGB"), path, PICTURE_BYTES)


def views_per_tank(folder: Path, tanks: pd.DataFrame) -> pd.DataFrame:
    """How many saved tiles label each distinct tank of the training images."""
    rows = []
    chosen = tanks[
        (tanks["role"] == "train") & ~tanks["rejected"] & (tanks["diameter"] >= dataset.SMALLEST)
    ]
    for scene, here in chosen.groupby("scene"):
        corners = read_tiles(folder, scene)["corners"]
        members = tile_members(full_boxes(here), corners)
        count = np.bincount([index for index, _, _ in members], minlength=len(here))
        rows.append(here[["satellite", "osm_id"]].assign(views=count))
    views = pd.concat(rows)
    views = views[views["views"] > 0]
    return views.groupby(["satellite", "osm_id"], as_index=False)["views"].sum()


def found_groups(found: pd.DataFrame) -> dict[str, list[tuple[str, pd.Series]]]:
    diameter, hidden, gap = found["diameter"], found["hidden"], found["gap_m"]
    sizes = zip(SIZE_EDGES[:-1], SIZE_EDGES[1:], strict=True)
    names = ["20-25", "25-30", "30-40", "40-60", "60+"]
    return {
        "diameter, m": [
            (name, (diameter >= low) & (diameter < high))
            for name, (low, high) in zip(names, sizes, strict=True)
        ],
        "footprint covered": [
            ("none", hidden == 0),
            ("to 1/4", (hidden > 0) & (hidden <= 0.25)),
            ("to 1/2", (hidden > 0.25) & (hidden <= 0.5)),
            ("over 1/2", hidden > 0.5),
        ],
        "gap to next tank, m": [
            ("under 3", gap < 3),
            ("3-8", (gap >= 3) & (gap < 8)),
            ("8-20", (gap >= 8) & (gap < 20)),
            ("over 20", gap >= 20),
        ],
    }


def draw_found(found: pd.DataFrame, path: Path) -> None:
    groups = found_groups(found)
    figure, axes = panels(3, 3.0)
    for axis, (title, parts) in zip(axes, groups.items(), strict=True):
        for budget, colour, mark in ((20, figures.GREY, "s"), (50, figures.ORANGE, "o")):
            shares = [100 * found[inside][f"found_{budget}"].mean() for _, inside in parts]
            axis.plot(shares, color=colour, marker=mark, label=f"{budget} wrong per 100 km²")
        names = [f"{name}\n{int(inside.sum())}" for name, inside in parts]
        axis.set_xticks(range(len(parts)), names, fontsize=7)
        axis.set_ylim(30, 100)
        axis.set_xlabel(f"{title}\n(tanks below each group)", fontsize=8)
    axes[0].set_ylabel("held-out tanks found, %")
    axes[0].legend(fontsize=7, loc="lower right")
    pictures.save(figure, path)


def draw_missed(folder: Path, found: pd.DataFrame, path: Path) -> None:
    cells = []
    for reason, port, osm_id in MISSED:
        tank = found[(found["port"] == port) & (found["osm_id"] == osm_id)].iloc[0]
        box = full_boxes(tank.to_frame().T)[0]
        text = f"{reason}: {port}, {tank['diameter']:.0f} m"
        cells.append(crop(folder, tank["scene"], box, "#ffd400", text))
    grid(cells, 5, path)


def draw_wrong(folder: Path, scenes: pd.DataFrame, wrong: pd.DataFrame, path: Path) -> None:
    """The strongest wrong boxes of Los Angeles that lie whole in a saved tile."""
    scene = scenes[(scenes["port"] == "Los Angeles") & (scenes["satellite"] == "ICEYE")]
    scene = scene["scene"].iloc[0]
    corners = read_tiles(folder, scene)["corners"]
    chosen = wrong[wrong["scene"] == scene].sort_values("score", ascending=False)
    cells = []
    for find in chosen.itertuples():
        inside = (
            (corners[:, 0] <= find.top)
            & (corners[:, 0] + tiles.TILE >= find.bottom)
            & (corners[:, 1] <= find.left)
            & (corners[:, 1] + tiles.TILE >= find.right)
        )
        if inside.any():
            box = (find.left, find.top, find.right, find.bottom)
            cells.append(crop(folder, scene, box, "#ff4d4d", f"score {find.score:.2f}"))
        if len(cells) == 8:
            break
    grid(cells, 4, path)


def draw(folder: Path, out: Path = ROOT / "docs" / "images" / "data") -> None:
    data = load()
    tanks = tank_table(data)
    images = image_table(folder, data["scenes"])
    places, finds = held_out(data)
    outcome, wrong, limits = outcomes(places, data["visible"], finds)
    found = outcome.merge(tanks, on=["scene", "osm_id"], how="left")
    draw_balance(tanks, images, views_per_tank(folder, tanks), out / "balance.png")
    draw_sizes(tanks, out / "sizes.png")
    draw_imaging(data["scenes"], images, out / "imaging.png")
    draw_tiles(folder, images, out / "tiles.webp")
    draw_toned(folder, images, out / "toned.webp")
    draw_found(found, out / "found.png")
    draw_missed(folder, found, out / "missed.webp")
    draw_wrong(folder, data["scenes"], wrong, out / "wrong.webp")
    print_radiometry(images)
    print_outliers(tanks, images, data["scenes"], wrong, limits[50])


def outlying(values: pd.Series) -> pd.Series:
    """More than 1.5 interquartile ranges outside the quartiles."""
    low, high = values.quantile(0.25), values.quantile(0.75)
    reach = 1.5 * (high - low)
    return (values < low - reach) | (values > high + reach)


def overlapping_pairs(tanks: pd.DataFrame) -> pd.DataFrame:
    """Training boxes of one image whose centres are closer than half their summed radii."""
    chosen = tanks[
        (tanks["role"] == "train") & ~tanks["rejected"] & (tanks["diameter"] >= dataset.SMALLEST)
    ]
    rows = []
    for _, here in chosen.groupby("scene"):
        points = here[["row", "col"]].to_numpy(float)
        radius = here["radius"].to_numpy(float)
        for first, second in cKDTree(points).query_pairs(radius.max()):
            gap = np.hypot(*(points[first] - points[second]))
            if gap < 0.5 * (radius[first] + radius[second]):
                pair = sorted(here["osm_id"].iloc[[first, second]])
                port, satellite = here["port"].iloc[0], here["satellite"].iloc[0]
                rows.append((satellite, port, " ".join(pair)))
    return pd.DataFrame(rows, columns=["satellite", "port", "pair"])


def print_outliers(tanks: pd.DataFrame, images: pd.DataFrame, scenes, wrong, limit) -> None:
    counted = tanks[(tanks["role"] == "train") & tanks["counts"]]
    large = counted[counted["diameter"] > 100]
    print(large.groupby(["satellite", "port"])["osm_id"].agg(["size", "nunique"]))
    print(overlapping_pairs(tanks).groupby(["satellite", "port"])["pair"].agg(["size", "nunique"]))
    train = images[images["role"] == "train"].merge(scenes[["scene", "area_km2"]], on="scene")
    train["tanks"] = train["scene"].map(counted["scene"].value_counts()).fillna(0)
    boxes = wrong[wrong["score"] > limit]["scene"].value_counts()
    rate = 100 * train["scene"].map(boxes).fillna(0) / train["area_km2"]
    train["wrong"] = rate.where(train["satellite"] == "ICEYE")
    for satellite, group in train.groupby("satellite"):
        for column in ("median", "tile_std", "flat_spread", "tanks", "wrong"):
            values = group[column].dropna()
            if len(values):
                far = group.loc[values[outlying(values)].index, ["port", column]]
                print(satellite, column, "middle", values.median().round(1), far.values.tolist())


def print_radiometry(images: pd.DataFrame) -> None:
    train = images[images["role"] == "train"]
    columns = ["median", "p75", "p95", "floor", "tile_std", "flat_spread"]
    print(train.groupby("satellite")[columns].median().round(1).T)
    umbra = train[train["satellite"] == "Umbra"]
    print(umbra[[f"toned_{column}" for column in columns]].median().round(1))
    print(images[images["role"] == "tune"][columns].round(1).T)
    print(train.groupby("satellite")["median"].agg(["min", "max"]))


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", type=Path, help="tiles of version 1.0, which are not public")
    draw(parser.parse_args(arguments).tiles)


if __name__ == "__main__":
    main()
