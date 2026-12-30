"""The few pictures the notebook draws."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from tanks import patches
from tanks.level import ROOF_INSET

ORANGE, INK, GREY, PALE = "#e8541a", "#1d1f22", "#8b8f94", "#d9dbdd"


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


def three_rings(picture: np.ndarray, tank: pd.Series):
    """A close-up twice, the second with the rings of its row in results/levels_from_list.csv."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for axis in axes:
        show(axis, picture)
    middle, pixel = patches.SIZE / 2, patches.PIXEL
    col, foot = middle + tank["foot_side"] / pixel, middle - tank["foot_up"] / pixel
    parts = (
        ("foot", 0, tank["radius"], "white", 1),
        (f"top edge, {tank['wall']:.1f} m", tank["wall"], tank["radius"], "white", -1),
        (f"roof, {tank['level']:.1f} m", tank["level"], tank["radius"] - ROOF_INSET, ORANGE, 0),
    )
    for name, height, radius, colour, tilt in parts:
        row, reach = foot - tank["layover"] * height / pixel, radius / pixel
        axes[1].add_patch(Circle((col, row), reach, fill=False, ec=colour, lw=1.6))
        edge = (col + reach * np.cos(tilt * 0.7), row + reach * np.sin(tilt * 0.7))
        axes[1].annotate(name, edge, xytext=(8, -4), textcoords="offset points", color=colour)
    figure.tight_layout()
    return figure


def against(
    truth: pd.Series,
    measured: pd.Series,
    unread: pd.Series,
    allowed: float,
    labels: tuple[str, str],
):
    """Measured against true heights, with the true heights of the tanks without a reading."""
    figure, axis = plt.subplots(figsize=(4.8, 4.8))
    top = max(truth.max(), measured.max(), unread.max()) + 2
    low, high = [-allowed, top - allowed], [allowed, top + allowed]
    axis.fill_between([0, top], low, high, color=PALE, label=f"within {allowed:g} m")
    axis.scatter(truth, measured, s=16, color=ORANGE, linewidths=0, label=f"level ({len(truth)})")
    marks = {"marker": "|", "color": INK, "s": 60, "linewidths": 1, "clip_on": False}
    axis.scatter(unread, np.zeros(len(unread)), label=f"cannot be read ({len(unread)})", **marks)
    axis.set(xlim=(0, top), ylim=(0, top), xlabel=labels[0], ylabel=labels[1])
    axis.set_xticks(np.arange(0, top, 5))
    axis.set_yticks(np.arange(0, top, 5))
    axis.legend(loc="upper left", fontsize=8)
    return figure
