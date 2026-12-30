"""The few pictures the notebook draws."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from tanks import patches, rings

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


def three_rings(picture: np.ndarray, reading: pd.Series):
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for axis in axes:
        show(axis, picture)
    middle, pixel = patches.SIZE / 2, patches.PIXEL
    col = middle + (reading["shift_side"] + reading["side"]) / pixel
    foot = middle - (reading["shift_up"] + reading["base"]) / pixel
    outer, inner = reading["radius"], reading["radius"] - rings.SHELL_INSET
    parts = (
        ("foot", 0, outer, "white", 1),
        (f"top edge, {reading['wall']:.1f} m", reading["wall"], outer, "white", -1),
        (f"roof, {reading['roof']:.1f} m", reading["roof"] + rings.ROOF_RING, inner, ORANGE, 0),
    )
    for name, height, radius, colour, tilt in parts:
        row, reach = foot - reading["layover"] * height / pixel, radius / pixel
        axes[1].add_patch(Circle((col, row), reach, fill=False, ec=colour, lw=1.6))
        edge = (col + reach * np.cos(tilt * 0.7), row + reach * np.sin(tilt * 0.7))
        axes[1].annotate(name, edge, xytext=(8, -4), textcoords="offset points", color=colour)
    figure.tight_layout()


def against(truth: pd.Series, measured: pd.Series, allowed: float, labels: tuple[str, str]):
    figure, axis = plt.subplots(figsize=(4.2, 4.2))
    top = max(truth.max(), measured.max()) + 2
    low, high = [-allowed, top - allowed], [allowed, top + allowed]
    axis.fill_between([0, top], low, high, color=PALE, label=f"within {allowed:g} m")
    axis.scatter(truth, measured, s=16, color=ORANGE, linewidths=0)
    axis.set(xlim=(0, top), ylim=(0, top), xlabel=labels[0], ylabel=labels[1])
    axis.set_xticks(np.arange(0, top, 5))
    axis.set_yticks(np.arange(0, top, 5))
    axis.legend(loc="upper left")
