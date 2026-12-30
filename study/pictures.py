"""Draw the pictures of the experiment page from the saved records."""

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from PIL import Image

from study import figures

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
    "iceye_umbra_more_labels_speckle": "#9b2d6f",
}
RESERVED = {
    "base": figures.INK,
    "base_ibm": "#8c6d46",
    "flip": "#257de0",
    "speckle": "#f47230",
    "scale": "#00b894",
    "map_only": "#f2a600",
    "empty": "#ee7fac",
    "frozen": "#008a17",
    "large": "#6a4ce2",
    "mean_of_three": "#ec4647",
    "mean_of_three_ibm": "#8b1e3f",
    "balanced": "#9aab00",
    "iceye_stage": "#c400c4",
    "relabel": "#00a6c8",
    "mean_of_three_relabel": "#006d77",
    "more_ports": "#3d2b8e",
    "toned": "#5b6b73",
    "final": "#b3001b",
    "final_mean_of_three": "#14365c",
}
OUTCOMES = ("seed", "epochs_run", "best_epoch")
REFERENCE = "base"
RECIPE = ("satellites", "model", "pretrained_weights", "training_images", "tiles", "boxes")
RECIPE += ("data_commit", "label_source", "fold", "gpu", "software")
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


def recipe(record: dict) -> str:
    settings = record.get("settings", {}).items()
    fields = {key: record.get(key) for key in RECIPE}
    fields["settings"] = {key: value for key, value in settings if key not in OUTCOMES}
    return json.dumps(fields, sort_keys=True)


def groups(records: list[dict]) -> list[tuple[str, list[dict]]]:
    found = {}
    for record in records:
        key = record.get("group") or recipe(record)
        name = record.get("group") or record["run"]
        found.setdefault(key, (name, []))[1].append(record)
    return list(found.values())


def colours(records: list[dict]) -> dict[str, str]:
    others = itertools.cycle(OTHER_COLOURS)
    paint = {}
    for name, members in groups(records):
        colour = members[0].get("color") or COLOURS.get(name) or next(others)
        paint |= {record["run"]: colour for record in members}
    return paint


def label(name: str, members: list[dict]) -> str:
    unit = "models" if "half" in members[0] else "runs"
    return name if len(members) == 1 else f"{name} ({len(members)} {unit})"


def save(figure, path: Path):
    figure.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(figure)


def stacked(panels: int, height: float, **shared):
    figures.style()
    figure, axes = plt.subplots(panels, 1, figsize=(WIDTH, height), layout="constrained", **shared)
    return figure, np.atleast_1d(axes)


def legend(figure, axis):
    handles, names = axis.get_legend_handles_labels()
    columns = 1 if max(map(len, names), default=0) > 26 else 2
    figure.legend(handles, names, loc="outside lower center", ncols=columns, fontsize=8)


def training(records: list[dict], histories: dict[str, pd.DataFrame], path: Path):
    figures.style()
    paint = colours(records)
    shown = groups([r for r in records if r["run"] in histories])
    rows = -(-len(shown) // 2)
    figure = plt.figure(figsize=(WIDTH, 3.1 * rows), layout="constrained")
    cells = np.atleast_1d(figure.subfigures(rows, 2)).ravel()
    every = pd.concat(histories.values())
    limits = {
        "train_loss": (every["train_loss"].min() - 0.5, every["train_loss"].max() + 0.5),
        "map_50_95": (every["map_50_95"].min() - 0.02, every["map_50_95"].max() + 0.02),
    }
    for cell, (name, members) in zip(cells, shown, strict=False):
        axes = cell.subplots(2, 1, sharex=True)
        cell.suptitle(label(name, members), fontsize=8, fontweight="bold")
        colour = paint[members[0]["run"]]
        for axis, column, title in zip(axes, limits, ("loss", "mAP50-95"), strict=True):
            for record in members:
                epochs = histories[record["run"]]
                number = epochs["epoch"] + 1
                best = int(epochs["map_50_95"].to_numpy().argmax())
                width = 2 if len(members) == 1 else 0.8
                axis.plot(number, epochs[column], color=colour, lw=width)
                axis.plot(
                    number.iloc[best], epochs[column].iloc[best], "o", color=figures.INK, ms=4
                )
            if len(members) > 1:
                stack = pd.concat([histories[r["run"]].set_index("epoch") for r in members])
                seen = stack.groupby(level=0)[column]
                mean = seen.mean()[seen.count() == len(members)]
                axis.plot(mean.index + 1, mean, color=colour, lw=2)
            axis.set_ylabel(title, fontsize=9)
            axis.set_ylim(limits[column])
            axis.set_xlim(0.5, every["epoch"].max() + 1.5)
            axis.tick_params(labelsize=9)
        axes[1].set_xlabel("epoch", fontsize=9)
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    save(figure, path)


def port_curves(records: list[dict], port: str, key: str) -> list[tuple]:
    paint = colours(records)
    result = []
    for name, members in groups(records):
        curves = [m.get("scores", {}).get("ports", {}).get(port, {}).get(key) for m in members]
        curves = [[np.nan if v is None else v for v in curve] for curve in curves if curve]
        if curves:
            trained = bool(members[0]["satellites"])
            result.append((label(name, members), paint[members[0]["run"]], trained, curves))
    return result


def lines(axis, places, curves: list[tuple]):
    for name, colour, _, members in curves:
        if len(members) > 1:
            for values in members:
                axis.plot(places, values, color=colour, lw=0.7, alpha=0.5)
        axis.plot(places, np.mean(members, axis=0), color=colour, lw=2, label=name)


def split(curves: list[tuple]) -> tuple[tuple, tuple | None]:
    high = [v for _, _, trained, members in curves if trained for c in members for v in c]
    low = [v for _, _, trained, members in curves if not trained for c in members for v in c]
    if not high or not low:
        return (0, 100), None
    floor, roof = int((min(high) - 5) // 10 * 10), int(-(-(max(low) + 2) // 10) * 10)
    return ((floor, 100), (0, roof)) if floor > roof else ((0, 100), None)


def break_marks(upper, lower):
    upper.spines["bottom"].set_visible(False)
    upper.tick_params(axis="x", length=0, labelbottom=False)
    style = {"marker": [(-1, -0.6), (1, 0.6)], "ms": 8, "ls": "none", "color": figures.GREY}
    upper.plot([0], [0], transform=upper.transAxes, clip_on=False, **style)
    lower.plot([0], [1], transform=lower.transAxes, clip_on=False, **style)


def found(records: list[dict], budgets: list[int], path: Path):
    figures.style()
    figure = plt.figure(figsize=(WIDTH, 10.0), layout="constrained")
    panels = figure.subfigures(len(PORTS), 1)
    for panel, port in zip(panels, PORTS, strict=True):
        curves = port_curves(records, port, "found_curve")
        top, bottom = split(curves)
        ratios = [4, 1] if bottom else [1]
        axes = np.atleast_1d(panel.subplots(len(ratios), 1, sharex=True, height_ratios=ratios))
        for axis, limits in zip(axes, [top, bottom], strict=False):
            lines(axis, budgets, curves)
            axis.set_xscale("log")
            axis.set_ylim(limits)
            axis.grid(axis="y", color=figures.PALE, lw=0.6)
        if bottom:
            break_marks(*axes)
        ticks = [5, 10, 20, 50, 100, 200]
        axes[-1].set_xticks(ticks, ticks)
        axes[-1].minorticks_off()
        axes[0].set_title(f"Tanks found, {port.title()}", fontsize=10)
        axes[0].set_ylabel("tanks found, %")
        axes[-1].set_xlabel("wrong boxes per 100 km²")
    legend(figure, figure.axes[0])
    save(figure, path)


def bases_of(run: dict, members: dict[str, list[dict]]) -> list[dict]:
    """The named base of the same seed; every seed of base where none is named."""
    group = run.get("compare_with", REFERENCE)
    if run.get("combines") or "compare_with" not in run:
        return members[group]
    seed = run["settings"]["seed"]
    return [other for other in members[group] if other["settings"]["seed"] == seed]


def panels(records: list[dict]) -> list[tuple[str, list[dict], list[str], list]]:
    """Each recipe but base: its runs, the names of its bases and their curves."""
    members = dict(groups([r for r in records if r.get("held_out")]))
    result = []
    for name, runs in members.items():
        if name == REFERENCE:
            continue
        found = {other["run"]: other for run in runs for other in bases_of(run, members)}
        bases = list(dict.fromkeys(other.get("group") or other["run"] for other in found.values()))
        curves = [other["held_out"]["found_curve"] for other in found.values()]
        result.append((name, runs, bases, curves))
    return result


def panel_title(run: str, bases: list[str]) -> str:
    """Two bases go on a second line, so that the title stays inside its panel."""
    return f"{run}{chr(10) if len(bases) > 1 else ' '}against {', '.join(bases)}"


def panel(axis, budgets: list[int], shown: tuple, paint: dict[str, str], floor: int):
    name, runs, bases, against = shown
    base = paint[bases[0]] if len(bases) == 1 else figures.INK
    axis.plot(budgets, np.mean(against, axis=0), color=base, lw=1.4)
    curves = [run["held_out"]["found_curve"] for run in runs]
    lines(axis, budgets, [(name, paint[name], True, curves)])
    axis.set_ylim(floor if runs[0].get("satellites", True) else 0, 100)
    axis.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    axis.set_xticks(ticks, ticks)
    axis.minorticks_off()
    axis.tick_params(labelsize=8)
    axis.grid(axis="y", color=figures.PALE, lw=0.6)
    seeds = f" ({len(runs)} seeds)" if len(runs) > 1 else ""
    axis.set_title(panel_title(f"{name}{seeds}", bases), fontsize=9)


def held_out(records: list[dict], budgets: list[int], path: Path):
    shown = panels(records)
    by_run = colours(records)
    paint = {name: by_run[members[0]["run"]] for name, members in groups(records)}
    trained = [r for r in records if r.get("held_out") and r.get("satellites", True)]
    lowest = min((v for r in trained for v in r["held_out"]["found_curve"]), default=0)
    figures.style()
    rows = max(-(-len(shown) // 2), 1)
    size = (WIDTH * 1.3, 2.2 * rows + 0.6)
    figure, axes = plt.subplots(rows, 2, figsize=size, layout="constrained", squeeze=False)
    for axis, one in zip(axes.flat, shown, strict=False):
        panel(axis, budgets, one, paint, max(int((lowest - 3) // 10 * 10), 0))
    for axis in axes.flat[len(shown) :]:
        axis.axis("off")
    figure.suptitle("Tanks found on held-out training ports", fontsize=10, fontweight="bold")
    figure.supxlabel("wrong boxes per 100 km²", fontsize=9)
    figure.supylabel("tanks found, %", fontsize=9)
    save(figure, path)


def precision_recall(records: list[dict], path: Path):
    figure, axes = stacked(2, 8.4)
    for axis, port in zip(axes, PORTS, strict=True):
        curves = port_curves(records, port, "precision_curve")
        if curves:
            lines(axis, np.arange(1, len(curves[0][3][0]) + 1), curves)
        axis.set(xlim=(50, 100), ylim=(0, 103))
        axis.grid(color=figures.PALE, lw=0.6)
        axis.set_title(f"Precision against recall, {port.title()}", fontsize=10)
        axis.set_xlabel("recall, %")
        axis.set_ylabel("precision, %")
    legend(figure, axes[0])
    save(figure, path)


def bars(axis, names: list[str], values: list[float], paint: list[str], title: str, runs=None):
    places = np.arange(len(names))
    drawn = axis.barh(places, values, color=paint, height=0.7)
    ends = values
    if runs and any(len(members) > 1 for members in runs):
        dots = [(v, p) for p, members in enumerate(runs) if len(members) > 1 for v in members]
        axis.scatter(*zip(*dots, strict=True), s=12, color=figures.INK, zorder=3)
        ends = [max(members) for members in runs]
    for place, value, end in zip(places, values, ends, strict=True):
        axis.text(end + 1.5, place, f"{value:.1f}", va="center", fontsize=8, color=figures.INK)
    assert len(drawn) == len(names)
    axis.set_yticks(places, names, fontsize=8)
    axis.tick_params(axis="y", colors=figures.INK, length=0)
    axis.invert_yaxis()
    axis.set_xlim(0, 115)
    axis.set_xticks(range(0, 101, 25))
    axis.tick_params(axis="x", labelsize=8)
    axis.set_title(title, fontsize=10)


def by_diameter(records: list[dict], path: Path):
    scored = [r for r in records if "by_diameter" in r.get("scores", {})]
    shown = groups(scored)
    paint = colours(records)
    names = [label(name, members) for name, members in shown]
    fills = [paint[members[0]["run"]] for _, members in shown]
    figure, axes = stacked(len(SIZES), len(SIZES) * (0.7 + 0.24 * len(shown)))
    for axis, size in zip(axes, SIZES, strict=True):
        runs = [[m["scores"]["by_diameter"][size]["found"] for m in part] for _, part in shown]
        tanks = scored[0]["scores"]["by_diameter"][size]["tanks"]
        values = [float(np.mean(part)) for part in runs]
        bars(axis, names, values, fills, f"Diameter {size}: {tanks} tanks", runs)
    axes[-1].set_xlabel("tanks found, %")
    save(figure, path)


def seen_unseen(members: list[dict], name: str, paint: str, path: Path):
    scores = [record["scores"] for record in members]
    parts = [
        (GROUPS[k], [s["training_ports"][k] for s in scores]) for k in scores[0]["training_ports"]
    ]
    seen = len(parts)
    parts += [(port.title(), [s["ports"][port] for s in scores]) for port in PORTS]
    names = [f"{title} ({part[0]['images']})" for title, part in parts]
    fills = [paint] * seen + [figures.PALE] * (len(parts) - seen)
    figure, axes = stacked(len(BUDGETS), 6.8)
    figure.suptitle(f"Tanks found by {label(name, members)}", fontsize=10, fontweight="bold")
    for axis, budget in zip(axes, BUDGETS, strict=True):
        runs = [[one[f"found_{budget}"] for one in part] for _, part in parts]
        values = [float(np.mean(part)) for part in runs]
        bars(axis, names, values, fills, f"{budget} wrong boxes per 100 km²", runs)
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
