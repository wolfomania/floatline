"""Tables and pictures of the notebook that are built from the saved records."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from tanks import figures, held, pictures, report, score, scoring
from tanks.render import PIXEL

RECORDS = report.RECORDS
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
        "aligned images": role[role.index.isin(places["scene"])].value_counts(),
        "images left out by the check": role[role.index.isin(gone["scene"])].value_counts(),
        "tanks rejected by the check": errors["scene"].map(role).value_counts(),
        "tanks counted": visible.loc[visible["counts"], "scene"].map(role).value_counts(),
    }
    table = pd.DataFrame(columns).reindex(columns["images"].index.sort_values())
    return table.fillna(0).astype(int)


def training_curves(histories: dict[str, pd.DataFrame]):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    shades = [figures.ORANGE, figures.INK, figures.GREY]
    for index, (name, history) in enumerate(histories.items()):
        halves = history.groupby(history.get("half", pd.Series(0, history.index)))
        for half, epochs in halves:
            number = epochs["epoch"] + 1
            style = {"color": shades[index % len(shades)], "ls": "--" if half else "-"}
            axes[0].plot(number, epochs["train_loss"], label=f"{name}, half {half}", **style)
            axes[1].plot(number, epochs["map_50_95"], **style)
    axes[0].set(xlabel="epoch", ylabel="training loss")
    axes[1].set(xlabel="epoch", ylabel="validation mAP50-95")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    return figure


def found_curves(curves: dict[str, list[float]]):
    figure, axis = plt.subplots(figsize=(6, 3.6))
    colours = [figures.ORANGE, figures.INK, figures.GREY]
    for index, (name, shares) in enumerate(curves.items()):
        colour = colours[index % len(colours)]
        axis.plot(scoring.CURVE_BUDGETS, shares, color=colour, lw=2, label=name)
    ticks = [5, 10, 20, 50, 100, 200]
    axis.set_xscale("log")
    axis.set_xticks(ticks, ticks)
    axis.minorticks_off()
    axis.set(xlabel="wrong boxes per 100 km²", ylabel="tanks found, %", ylim=(0, 100))
    axis.legend(loc="center right")
    return figure


def found_and_missed(picture: np.ndarray, boxes: pd.DataFrame, title: str):
    figure, axis = plt.subplots(figsize=(6, 6.6))
    figures.show(axis, picture, f"{title}, {boxes['run'].iloc[0]}")
    for kind, mark in pictures.MARKS.items():
        chosen = boxes[boxes["kind"] == kind]
        for box in chosen.itertuples():
            size = (box.right - box.left, box.bottom - box.top)
            axis.add_patch(Rectangle((box.left, box.top), *size, fill=False, **mark))
        label = f"{kind} ({len(chosen)})"
        axis.add_patch(Rectangle((-99, -99), 1, 1, fill=False, label=label, **mark))
    axis.set_xlim(0, picture.shape[1])
    axis.set_ylim(picture.shape[0], 0)
    handles, names = axis.get_legend_handles_labels()
    style = {"facecolor": figures.INK, "labelcolor": "white", "frameon": True}
    figure.legend(handles, names, loc="lower center", ncols=2, **style)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def example_file(run: str, folder: Path = RECORDS) -> Path:
    own = folder / f"examples_{run}.csv"
    return own if own.exists() else folder / "examples.csv"


def saved_finds(record: dict, role: str, fold: int) -> pd.DataFrame:
    if record.get("halves"):
        return held.finds(record, fold, role)
    return scoring.load_finds(report.ROOT / "cache" / f"finds_{record['volume_name']}_{role}.csv")


def example_boxes(record: dict, places, visible, fold: int = 0) -> pd.DataFrame:
    """Boxes in the window of each development crop in docs/, from the finds in cache/."""
    size, step = round(report.WINDOW_M / PIXEL), round(report.STEP_M / PIXEL)
    tables = []
    for port, role in scoring.PORTS.items():
        chosen = places[places["role"] == role]
        finds = saved_finds(record, role, fold)
        limit = score.threshold(score.grade(chosen, visible, finds), report.EXAMPLE_BUDGET)
        tanks = visible[visible["scene"].isin(chosen["scene"])]
        _, scene, top, left = report.best_window(tanks, size, step)
        boxes = report.judged(
            visible[visible["scene"] == scene], finds[finds["scene"] == scene], limit
        )
        boxes[scoring.BOXES] -= [left, top, left, top]
        boxes[scoring.BOXES] *= report.CROP_PIXELS / size
        inside = (boxes["right"] > 0) & (boxes["left"] < report.CROP_PIXELS)
        inside &= (boxes["bottom"] > 0) & (boxes["top"] < report.CROP_PIXELS)
        tables.append(boxes[inside].round(1).assign(port=port, scene=scene, run=record["run"]))
    return pd.concat(tables, ignore_index=True)


def exam_table(result: dict) -> pd.DataFrame:
    rows = []
    for stage, stage_name in STAGES.items():
        for labels, labels_name in SETS.items():
            if stage not in result:
                continue
            for method in ("finder", "ring search"):
                values = result[stage][labels]["methods"][method]
                row = {"boxes": stage_name, "labels": labels_name, "method": method}
                rows.append(row | {name: values[key] for key, name in FOUND.items()})
    return pd.DataFrame(rows)


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=example_boxes.__doc__)
    parser.add_argument("--run", required=True, help="name of a record in experiments/")
    parser.add_argument("--fold", type=int, default=0)
    options = parser.parse_args(arguments)
    records = {record["run"]: record for record in report.read_records()}
    places, visible = report.labelled(scoring.LABEL_COMMIT)
    boxes = example_boxes(records[options.run], places, visible, options.fold)
    target = RECORDS / f"examples_{options.run}.csv"
    boxes.to_csv(target, index=False)
    print(target.name)


if __name__ == "__main__":
    main()
