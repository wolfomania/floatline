"""The few pictures the notebook draws."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

from tanks import patches, rings, score

ORANGE, INK, GREY, PALE = "#e8541a", "#1d1f22", "#8b8f94", "#d9dbdd"
BUDGETS = np.array([5, 10, 20, 50, 100, 200])


def style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "figure.facecolor": "white",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "xtick.color": GREY,
            "ytick.color": GREY,
            "legend.frameon": False,
        }
    )


def show(axis, picture: np.ndarray, title: str = ""):
    axis.imshow(picture, cmap="gray", vmin=40, vmax=215)
    axis.set_title(title, fontsize=9, fontweight="normal")
    axis.axis("off")


def gallery(pictures: dict[str, np.ndarray]):
    figure, axes = plt.subplots(1, len(pictures), figsize=(2.6 * len(pictures), 2.9))
    for axis, (title, picture) in zip(axes, pictures.items(), strict=True):
        show(axis, picture, title)
    figure.tight_layout()


def tank_sizes(outlines: pd.DataFrame):
    figure, axis = plt.subplots(figsize=(6, 2.6))
    axis.hist(outlines["diameter"], bins=np.arange(0, 102, 2), color=GREY)
    axis.axvline(20, color=ORANGE)
    axis.text(21.5, axis.get_ylim()[1] * 0.9, "tested from 20 m", color=ORANGE)
    axis.set(xlabel="tank width, m", ylabel="tanks")


def boxes(picture: np.ndarray, finds: pd.DataFrame, title: str = ""):
    figure, axis = plt.subplots(figsize=(7, 7))
    show(axis, picture, title)
    for find in finds.itertuples():
        size = (find.right - find.left, find.bottom - find.top)
        axis.add_patch(Rectangle((find.left, find.top), *size, fill=False, ec=ORANGE, lw=1.2))


def three_rings(picture: np.ndarray, reading: pd.Series):
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    middle, pixel = patches.SIZE / 2, patches.PIXEL
    col = middle + (reading.shift_side + reading.side) / pixel
    row = middle - (reading.shift_up + reading.base) / pixel
    parts = {
        "ground": (0, reading.radius, INK),
        "top edge": (reading.wall, reading.radius, GREY),
        "roof": (reading.roof + rings.ROOF_RING, reading.radius - rings.SHELL_INSET, ORANGE),
    }
    for axis in axes:
        show(axis, picture)
    for name, (height, radius, colour) in parts.items():
        line = "white" if name != "roof" else colour
        centre = (col, row - reading.layover * height / pixel)
        axes[1].add_patch(Circle(centre, radius / pixel, fill=False, ec=line, lw=1.6))
        axes[1].annotate(
            f"{name}, {height:.1f} m" if height else name,
            (centre[0] + radius / pixel * 0.72, centre[1] - radius / pixel * 0.72),
            xytext=(8, 4),
            textcoords="offset points",
            color=line,
        )
    figure.tight_layout()


def recall_curves(graded: dict[str, pd.DataFrame]):
    figure, axis = plt.subplots(figsize=(6, 3.4))
    colours = dict(zip(graded, [ORANGE, INK, GREY], strict=False))
    for name, table in graded.items():
        found = [100 * score.recall(table, budget) for budget in BUDGETS]
        axis.plot(BUDGETS, found, color=colours[name], lw=2, marker="o", ms=4)
        axis.annotate(name, (BUDGETS[-1], found[-1]), xytext=(6, -3), textcoords="offset points")
    axis.set_xscale("log")
    axis.set_xticks(BUDGETS, BUDGETS)
    axis.minorticks_off()
    axis.set(xlabel="wrong boxes per 100 km²", ylabel="tanks found, %", ylim=(0, 100))


def against(truth: pd.Series, measured: pd.Series, allowed: float, labels: tuple[str, str]):
    figure, axis = plt.subplots(figsize=(4.2, 4.2))
    top = max(truth.max(), measured.max()) + 2
    axis.fill_between([0, top], [-allowed, top - allowed], [allowed, top + allowed], color=PALE)
    axis.scatter(truth, measured, s=16, color=ORANGE, linewidths=0)
    axis.set(xlim=(0, top), ylim=(0, top), xlabel=labels[0], ylabel=labels[1])
