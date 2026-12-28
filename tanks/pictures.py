"""Draw the pictures of the experiment page from the saved records."""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from PIL import Image

from tanks import figures

DPI = 160
WIDTH = 5.0
PORTS = ("tianjin", "rotterdam")
SIZES = ("20-30 m", "30-50 m", "over 50 m")
BUDGETS = (20, 50, 100)
COLOURS = {
    "ring search": figures.GREY,
    "iceye": figures.ORANGE,
    "iceye_low_rate": "#2a78d6",
    "iceye_umbra": "#1baf7a",
    "iceye_more_labels": "#4a3aa7",
    "iceye_umbra_more_labels": "#eda100",
}
OTHER_COLOURS = ("#e34948", "#e87ba4", "#008300", figures.INK)
GROUPS = {
    "ICEYE": "training ICEYE",
    "ICEYE, misplaced labels": "misplaced labels",
    "Umbra": "training Umbra",
}
MARKS = {
    "found": {"edgecolor": "#3fe0ff", "linestyle": "-", "linewidth": 1.8},
    "found, not counted": {"edgecolor": "#ffffff", "linestyle": "-", "linewidth": 1.0},
    "missed": {"edgecolor": "#ffd400", "linestyle": (0, (4, 2)), "linewidth": 2.0},
    "wrong": {"edgecolor": "#ff4d4d", "linestyle": (0, (1, 1)), "linewidth": 2.6},
}
GREYS = 48
BLENDS = (0.5, 1.0)


def colours(records: list[dict]) -> dict[str, str]:
    others = itertools.cycle(OTHER_COLOURS)
    return {r["run"]: r.get("color") or COLOURS.get(r["run"]) or next(others) for r in records}


def save(figure, path: Path):
    figure.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(figure)


def stacked(panels: int, height: float, **shared):
    figures.style()
    figure, axes = plt.subplots(panels, 1, figsize=(WIDTH, height), layout="constrained", **shared)
    return figure, np.atleast_1d(axes)


def legend(figure, axis, columns: int = 2):
    handles, names = axis.get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=columns, fontsize=8)


def training(records: list[dict], histories: dict[str, pd.DataFrame], path: Path):
    figures.style()
    shown = [r for r in records if r["run"] in histories]
    paint = colours(records)
    rows = -(-len(shown) // 2)
    figure = plt.figure(figsize=(WIDTH, 3.1 * rows), layout="constrained")
    cells = np.atleast_1d(figure.subfigures(rows, 2)).ravel()
    every = pd.concat(histories.values())
    limits = {
        "train_loss": (every["train_loss"].min() - 0.5, every["train_loss"].max() + 0.5),
        "map_50_95": (every["map_50_95"].min() - 0.02, every["map_50_95"].max() + 0.02),
    }
    for cell, record in zip(cells, shown, strict=False):
        epochs = histories[record["run"]]
        number = epochs["epoch"] + 1
        best = int(epochs["map_50_95"].to_numpy().argmax())
        axes = cell.subplots(2, 1, sharex=True)
        cell.suptitle(record["run"], fontsize=9, fontweight="bold")
        for axis, column, name in zip(axes, limits, ("loss", "mAP50-95"), strict=True):
            axis.plot(number, epochs[column], color=paint[record["run"]], lw=2)
            axis.plot(number.iloc[best], epochs[column].iloc[best], "o", color=figures.INK, ms=5)
            axis.set_ylabel(name, fontsize=9)
            axis.set_ylim(limits[column])
            axis.set_xlim(0.5, every["epoch"].max() + 1.5)
            axis.tick_params(labelsize=9)
        axes[1].set_xlabel("epoch", fontsize=9)
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    save(figure, path)


def found(records: list[dict], budgets: list[int], path: Path):
    figure, axes = stacked(2, 9.0)
    paint = colours(records)
    for axis, port in zip(axes, PORTS, strict=True):
        for record in records:
            curve = record.get("scores", {}).get("ports", {}).get(port, {}).get("found_curve")
            if curve:
                axis.plot(budgets, curve, color=paint[record["run"]], lw=2, label=record["run"])
        axis.set_xscale("log")
        ticks = [5, 10, 20, 50, 100, 200]
        axis.set_xticks(ticks, ticks)
        axis.minorticks_off()
        axis.set_ylim(0, 100)
        axis.grid(axis="y", color=figures.PALE, lw=0.6)
        axis.set_title(f"Tanks found, {port.title()}", fontsize=10)
        axis.set_xlabel("wrong boxes per 100 km²")
        axis.set_ylabel("tanks found, %")
    legend(figure, axes[0])
    save(figure, path)


def precision_recall(records: list[dict], path: Path):
    figure, axes = stacked(2, 7.6)
    paint = colours(records)
    for axis, port in zip(axes, PORTS, strict=True):
        for record in records:
            curve = record.get("scores", {}).get("ports", {}).get(port, {}).get("precision_curve")
            if curve:
                values = np.array([np.nan if v is None else v for v in curve])
                recall = np.arange(1, len(values) + 1)
                axis.plot(recall, values, color=paint[record["run"]], lw=2, label=record["run"])
        axis.set(xlim=(0, 100), ylim=(0, 103))
        axis.grid(color=figures.PALE, lw=0.6)
        axis.set_title(f"Precision against recall, {port.title()}", fontsize=10)
        axis.set_xlabel("recall, %")
        axis.set_ylabel("precision, %")
    legend(figure, axes[0])
    save(figure, path)


def bars(axis, names: list[str], values: list[float], paint: list[str], title: str):
    places = np.arange(len(names))
    drawn = axis.barh(places, values, color=paint, height=0.7)
    axis.bar_label(drawn, fmt="%.1f", padding=3, fontsize=8, color=figures.INK)
    axis.set_yticks(places, names, fontsize=8)
    axis.tick_params(axis="y", colors=figures.INK, length=0)
    axis.invert_yaxis()
    axis.set_xlim(0, 115)
    axis.set_xticks(range(0, 101, 25))
    axis.tick_params(axis="x", labelsize=8)
    axis.set_title(title, fontsize=10)


def by_diameter(records: list[dict], path: Path):
    shown = [r for r in records if "by_diameter" in r.get("scores", {})]
    paint = colours(records)
    figure, axes = stacked(len(SIZES), len(SIZES) * (0.7 + 0.24 * len(shown)))
    for axis, size in zip(axes, SIZES, strict=True):
        groups = [r["scores"]["by_diameter"][size] for r in shown]
        title = f"Diameter {size}: {groups[0]['tanks']} tanks"
        names = [r["run"] for r in shown]
        bars(axis, names, [g["found"] for g in groups], [paint[n] for n in names], title)
    axes[-1].set_xlabel("tanks found, %")
    save(figure, path)


def seen_unseen(record: dict, paint: str, path: Path):
    scores = record["scores"]
    groups = [(GROUPS[name], part) for name, part in scores["training_ports"].items()]
    groups += [(port.title(), scores["ports"][port]) for port in PORTS]
    names = [f"{name} ({part['images']})" for name, part in groups]
    seen = len(scores["training_ports"])
    fills = [paint] * seen + [figures.PALE] * (len(groups) - seen)
    figure, axes = stacked(len(BUDGETS), 6.8)
    figure.suptitle(f"Tanks found by {record['run']}", fontsize=10, fontweight="bold")
    for axis, budget in zip(axes, BUDGETS, strict=True):
        values = [part[f"found_{budget}"] for _, part in groups]
        bars(axis, names, values, fills, f"{budget} wrong boxes per 100 km²")
    axes[-1].set_xlabel("tanks found, %")
    save(figure, path)


def roof_type(roof: dict, rate: str, path: Path):
    models = [model for model in roof["models"] if "europoort" in model]
    names = [model["name"] for model in models]
    panels = (
        ("botlek", "Botlek, cross-validation (Umbra)"),
        ("europoort", "Europoort, Botlek thresholds (ICEYE)"),
    )
    figure, axes = stacked(len(panels), 4.2)
    figure.suptitle(
        f"Floating-roof readings recognised\nat {rate} wrong on fixed roofs",
        fontsize=10,
        fontweight="bold",
    )
    for axis, (area, title) in zip(axes, panels, strict=True):
        scores = [model[area][rate] for model in models]
        values = [score["recall"] for score in scores]
        places = np.arange(len(names))
        axis.barh(places, values, color=figures.GREY, height=0.7)
        spread = [
            [score["recall"] - score["low"] for score in scores],
            [score["high"] - score["recall"] for score in scores],
        ]
        axis.errorbar(values, places, xerr=spread, fmt="none", ecolor=figures.INK, lw=1)
        for place, score in zip(places, scores, strict=True):
            label = f"{score['recall']:.1f}"
            axis.text(score["high"] + 2, place, label, va="center", fontsize=8)
        axis.set_yticks(places, names, fontsize=9)
        axis.tick_params(axis="y", colors=figures.INK, length=0)
        axis.invert_yaxis()
        axis.set_xlim(0, 100)
        axis.tick_params(axis="x", labelsize=8)
        axis.set_title(title, fontsize=10)
    axes[-1].set_xlabel("floating-roof readings recognised, %")
    save(figure, path)


def examples(crop: Path, boxes: pd.DataFrame, title: str, path: Path):
    figures.style()
    picture = np.asarray(Image.open(crop))
    figure, axis = plt.subplots(figsize=(WIDTH, WIDTH + 0.95), layout="constrained")
    axis.imshow(picture, cmap="gray", vmin=40, vmax=215)
    axis.set_title(title, fontsize=10)
    axis.axis("off")
    for kind, mark in MARKS.items():
        chosen = boxes[boxes["kind"] == kind]
        for box in chosen.itertuples():
            corner = (box.left, box.top)
            size = (box.right - box.left, box.bottom - box.top)
            axis.add_patch(Rectangle(corner, *size, fill=False, **mark))
        axis.add_patch(
            Rectangle((-99, -99), 1, 1, fill=False, label=f"{kind} ({len(chosen)})", **mark)
        )
    axis.set_xlim(0, picture.shape[1])
    axis.set_ylim(picture.shape[0], 0)
    handles, names = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        names,
        loc="outside lower center",
        ncols=2,
        facecolor=figures.INK,
        labelcolor="white",
        frameon=True,
    )
    save(figure, path)
    shrink(path)


def shrink(path: Path):
    levels = np.linspace(0, 255, GREYS)[:, None] * np.ones(3)
    marks = [np.array(to_rgb(mark["edgecolor"])) * 255 for mark in MARKS.values()]
    ground = np.array(to_rgb(figures.INK)) * 255
    blended = [ground + share * (mark - ground) for mark in marks for share in BLENDS]
    colours = np.round(np.vstack([levels, *blended])).astype("uint8")
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours.tobytes())
    picture = Image.open(path).convert("RGB")
    picture.quantize(palette=palette, dither=Image.Dither.NONE).save(path, optimize=True)
