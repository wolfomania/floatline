"""Tables and pictures of the notebook that are built from the saved records."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Rectangle
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import RPCTransformer

from study import exam, figures, pictures, report, scoring
from tanks import render, score
from tanks.frame import Frame
from tanks.render import PIXEL
from tanks.terrain import Ground

EXAMPLES = report.ROOT / "data" / "examples"
FINAL = "final_mean_of_three"
UNSEEN = "Copenhagen"
SHADES = [figures.ORANGE, "#f4a57f", "#8f300a"]
METHODS = {"finder": "average of three", "ring search": "ring search"}
COLUMNS = ["port", "row", "col", "width", "height", "kind", "score"]
STAGES = {"before": "before the judgement", "after": "after the judgement"}
SETS = {"after_label_check": "after the label check", "all_mapped": "all mapped tanks"}
FOUND = {
    "found_20": "20, %",
    "found_50": "50, %",
    "found_100": "100, %",
    "found_20_100": "20-100, %",
}


def members(run: str, records: list[dict]) -> list[dict]:
    named = {record["run"]: record for record in records}
    chosen = named[run]
    if "combines" not in chosen:
        return [chosen]
    return [
        record
        for record in records
        if record.get("group") == chosen["compare_with"]
        and record["settings"]["seed"] in chosen["combines"]
    ]


def found_table(scores: dict[str, dict]) -> pd.DataFrame:
    rows = {name: [values[key] for key in FOUND] for name, values in scores.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(FOUND.values()))


def label_counts(scenes, places, visible, errors, gone) -> pd.DataFrame:
    role = scenes.set_index("scene")["role"]
    columns = {
        "images": role.value_counts(),
        "aligned": role[role.index.isin(places["scene"])].value_counts(),
        "left out": role[role.index.isin(gone["scene"])].value_counts(),
        "rejected": errors["scene"].map(role).value_counts(),
        "counted": visible.loc[visible["counts"], "scene"].map(role).value_counts(),
    }
    table = pd.DataFrame(columns).reindex(columns["images"].index.sort_values())
    return table.fillna(0).astype(int)


def training_curves(histories: dict[str, pd.DataFrame]):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for index, (name, history) in enumerate(histories.items()):
        halves = history.groupby(history.get("half", pd.Series(0, history.index)))
        for half, epochs in halves:
            number = epochs["epoch"] + 1
            label = f"{name}, half {half}" if "half" in history else name
            style = {"color": SHADES[index % len(SHADES)], "ls": "--" if half else "-"}
            axes[0].plot(number, epochs["train_loss"], label=label, **style)
            axes[1].plot(number, epochs["map_50_95"], **style)
    axes[0].set(xlabel="epoch", ylabel="training loss")
    axes[1].set(xlabel="epoch", ylabel="validation mAP50-95")
    for axis in axes:
        axis.xaxis.get_major_locator().set_params(integer=True)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    return figure


def found_curves(curves: dict[str, list[float]]):
    figure, axis = plt.subplots(figsize=(6, 3.6))
    for name, shares in curves.items():
        colour = figures.GREY if name == "ring search" else figures.ORANGE
        axis.plot(scoring.CURVE_BUDGETS, shares, color=colour, lw=2, label=name)
    ticks = [5, 10, 20, 50, 100, 200]
    axis.set_xscale("log")
    axis.set_xticks(ticks, ticks)
    axis.minorticks_off()
    axis.set(xlabel="wrong boxes per 100 km²", ylabel="tanks found, %", ylim=(0, 100))
    axis.legend(loc="center right")
    return figure


def found_and_missed(picture: np.ndarray, boxes: pd.DataFrame, title: str):
    height = 6 * picture.shape[0] / picture.shape[1] + 1.2
    figure, axis = plt.subplots(figsize=(6, height))
    figures.show(axis, picture, title)
    for kind, mark in pictures.MARKS.items():
        chosen = boxes[boxes["kind"] == kind]
        for box in chosen.itertuples():
            corner = (box.col, box.row)
            axis.add_patch(Rectangle(corner, box.width, box.height, fill=False, **mark))
        label = f"{kind} ({len(chosen)})"
        axis.add_patch(Rectangle((-99, -99), 1, 1, fill=False, label=label, **mark))
    axis.set_xlim(0, picture.shape[1])
    axis.set_ylim(picture.shape[0], 0)
    handles, names = axis.get_legend_handles_labels()
    style = {"facecolor": figures.INK, "labelcolor": "white", "frameon": True}
    figure.legend(handles, names, loc="lower center", ncols=2, **style)
    figure.tight_layout(rect=(0, 0.9 / height, 1, 1))
    return figure


def window_boxes(places, visible, finds, limit: float) -> tuple[str, int, int, pd.DataFrame]:
    """The 1 km window with the most counted tanks and its boxes in pixels of the crop."""
    size, step = round(report.WINDOW_M / PIXEL), round(report.STEP_M / PIXEL)
    tanks = visible[visible["scene"].isin(places["scene"])]
    _, scene, top, left = report.best_window(tanks, size, step)
    found = finds[finds["scene"] == scene]
    boxes = report.judged(visible[visible["scene"] == scene], found, limit)
    scores = found[[*scoring.BOXES, "score"]].drop_duplicates(scoring.BOXES)
    boxes = boxes.merge(scores, on=scoring.BOXES, how="left")
    boxes[scoring.BOXES] -= [left, top, left, top]
    boxes[scoring.BOXES] *= report.CROP_PIXELS / size
    inside = (boxes["right"] > 0) & (boxes["left"] < report.CROP_PIXELS)
    inside &= (boxes["bottom"] > 0) & (boxes["top"] < report.CROP_PIXELS)
    boxes = boxes[inside].assign(
        row=boxes["top"],
        col=boxes["left"],
        width=boxes["right"] - boxes["left"],
        height=boxes["bottom"] - boxes["top"],
    )
    return scene, top, left, boxes[COLUMNS[1:]].reset_index(drop=True)


def write_examples(windows: dict, crop_of, folder: Path = EXAMPLES) -> pd.DataFrame:
    """One crop per port, without its rows outside the image, and the boxes of all crops."""
    folder.mkdir(parents=True, exist_ok=True)
    tables = []
    for port, chosen in windows.items():
        scene, top, left, boxes = window_boxes(*chosen)
        crop = crop_of(scene, top, left)
        lit = np.flatnonzero(crop.max(axis=1) > 0)
        target = folder / f"{port.lower()}.jpg"
        Image.fromarray(crop[lit[0] : lit[-1] + 1]).save(target, quality=85)
        boxes = boxes.assign(row=boxes["row"] - lit[0], port=port)
        tables.append(boxes[COLUMNS])
    table = pd.concat(tables, ignore_index=True).round({"score": 3})
    table[["row", "col", "width", "height"]] = table[["row", "col", "width", "height"]].round(1)
    table.to_csv(folder / "boxes.csv", index=False)
    return table


def rendered(scene: dict, view: dict, top: int, left: int) -> np.ndarray:
    """Redraw one window of a radar image from its public file."""
    size = round(report.WINDOW_M / PIXEL)
    frame = Frame(**view)
    box = tuple(float(scene[side]) for side in ("west", "south", "east", "north"))
    ground = Ground(box)
    with rasterio.open(f"/vsicurl/{scene['url']}") as source, RPCTransformer(source.rpcs) as turn:
        height = float(ground(frame.lon, frame.lat))
        factor = max(1, round(frame.pixel / render.ground_pixel(turn, frame, height)))
        overview = source.read(1, out_shape=(1024, 1024), resampling=Resampling.average)
        floor, reference = render.brightness_range(overview)
        grid = render.source_grid(frame, turn, ground, top, left, size)
        pixels = render.to_byte(render.sample(source, grid, factor), floor, reference)
    shape = (report.CROP_PIXELS, report.CROP_PIXELS)
    return np.asarray(Image.fromarray(pixels).resize(shape, Image.Resampling.BOX))


def example_windows() -> dict:
    """Tianjin and Rotterdam from the development finds, the unseen port from the test finds."""
    record = {r["run"]: r for r in report.read_records()}[FINAL]
    places, visible = report.labelled(record["scores"]["label_commit"])
    cache = report.ROOT / "cache"
    windows = {}
    for port, role in scoring.PORTS.items():
        chosen = places[places["role"] == role]
        finds = scoring.load_finds(cache / f"finds_{record['volume_name']}_{role}.csv")
        limit = score.threshold(score.grade(chosen, visible, finds), report.EXAMPLE_BUDGET)
        windows[port.title()] = (chosen, visible, finds, limit)
    places, visible = exam.tables([exam.TEST])
    finds = exam.read(cache / "exam" / exam.TEST / f"finds_{exam.FINDER}_{exam.TEST}.csv")
    limit = score.threshold(score.grade(places, visible, finds), report.EXAMPLE_BUDGET)
    windows[UNSEEN] = (places[places["port"] == UNSEEN], visible, finds, limit)
    return windows


def exam_table(result: dict) -> pd.DataFrame:
    rows = []
    for stage, stage_name in STAGES.items():
        for labels, labels_name in SETS.items():
            if stage not in result:
                continue
            for method, label in METHODS.items():
                values = result[stage][labels]["methods"][method]
                row = {"boxes": stage_name, "labels": labels_name, "method": label}
                rows.append(row | {name: values[key] for key, name in FOUND.items()})
    return pd.DataFrame(rows)


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Make data/examples again from cache/.")
    parser.parse_args(arguments)
    scenes = pd.read_csv(report.ROOT / "data" / "scenes.csv").set_index("scene", drop=False)
    frames = pd.read_csv(report.ROOT / "data" / "frames.csv").set_index("scene")

    def crop_of(scene: str, top: int, left: int) -> np.ndarray:
        return rendered(scenes.loc[scene].to_dict(), frames.loc[scene].to_dict(), top, left)

    table = write_examples(example_windows(), crop_of)
    print(table.value_counts(["port", "kind"]).sort_index().to_string())


if __name__ == "__main__":
    main()
