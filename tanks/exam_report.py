"""Write the section, the picture and the README block of the test on unseen ports."""

import argparse
import json
from pathlib import Path

import numpy as np

from tanks import exam, figures, pictures
from tanks.markdown import IMAGES, table
from tanks.scoring import CURVE_BUDGETS

FINDER_NAME = "average of three"
PICTURE = "test.png"
RECORDS = exam.ROOT / "experiments"
HELD_FINDER = "mean_of_three"
PAGE_NUMBERS = exam.ROOT / "page" / "assets" / "last.json"
HELD_RING = "ring_search_held_out"
SETS = ("after_label_check", "all_mapped")
STAGES = {"before": "before the judgement", "after": "after the judgement"}
BUDGETS = ("20", "50", "100")


def read(path: Path | None = None) -> dict | None:
    path = path or exam.RESULT
    return json.loads(path.read_text()) if path.exists() else None


def number(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def pair(values: list) -> str:
    return " / ".join(number(value) for value in values)


def stages(result: dict) -> list[str]:
    return [stage for stage in STAGES if stage in result]


def names(result: dict) -> dict[str, str]:
    """Method names of the result, in the order of the tables, with the names shown."""
    seeds = {run: f"seed {index}" for index, run in enumerate(result["seeds"], 1)}
    return {exam.FINDER: FINDER_NAME} | seeds | {exam.RING: exam.RING}


def counts(result: dict) -> list[int]:
    return [result["before"][part]["methods"][exam.FINDER]["tanks"] for part in SETS]


def images(result: dict) -> str:
    of = result["images"]
    checked, mapped = counts(result)
    return (
        f"Test images: {of['of']}. Used: {of['used']}. Left out without a certain alignment: "
        f"{of['without_certain_alignment']}. Left out after both readings: "
        f"{of['left_out_by_readers']}. Each cell gives the {checked} tanks counted after the label "
        f"check, then all {mapped} mapped tanks. Numbers are the % of tanks found; 20-100 is the "
        "mean over 20 to 100 wrong boxes per 100 km² and is the main number."
    )


def methods(result: dict, stage: str) -> str:
    header = ["method", *[f"found {budget}" for budget in BUDGETS], "found 20-100"]
    header += ["20-30 m, 20-100", "AP"]
    keys = [*[f"found_{budget}" for budget in BUDGETS], "found_20_100"]
    keys += ["tanks_20_30_m", "average_precision"]
    rows = []
    for name, shown in names(result).items():
        scores = [result[stage][part]["methods"][name] for part in SETS]
        cells = []
        for key in keys:
            values = [score[key] for score in scores]
            if key == "tanks_20_30_m":
                values = [value["found_20_100"] for value in values]
            cells.append(pair(values))
        rows.append([shown, *cells])
    return table(header, rows)


def differences(result: dict) -> str:
    header = ["wrong boxes per 100 km²"]
    header += [f"{STAGES[stage]}, {n} tanks" for stage in stages(result) for n in counts(result)]
    rows = []
    for key in exam.KEYS:
        cells = [key]
        for stage in stages(result):
            for part in SETS:
                row = result[stage][part]["finder_minus_ring_search"][key]
                cells.append(f"{row['difference']:+.1f} ({row['low']:.1f} to {row['high']:.1f})")
        rows.append(cells)
    return table(header, rows)


def targets(result: dict) -> str:
    wanted = {
        "at_least_8_of_10": "8 of 10 tanks found",
        "10_points_over_ring_search": "10 points over the ring search",
    }
    rows = []
    for key, name in wanted.items():
        for stage in stages(result):
            cells = [name, STAGES[stage]]
            for budget in exam.KEYS:
                met = [result[stage][part]["targets"][budget][key] for part in SETS]
                cells.append(" / ".join("yes" if one else "no" for one in met))
            rows.append(cells)
    header = ["target", "judgement", *[f"at {key}" for key in exam.KEYS]]
    return table(header, rows)


def ports(result: dict) -> str:
    shown = {exam.FINDER: FINDER_NAME, exam.RING: exam.RING}
    header = ["port", "tanks"]
    header += [f"{label}, {STAGES[stage]}" for label in shown.values() for stage in stages(result)]
    rows = []
    first = result["before"]
    for port in first[SETS[0]]["methods"][exam.FINDER]["ports"]:
        tanks = [first[part]["methods"][exam.FINDER]["ports"][port]["tanks"] for part in SETS]
        cells = [port, " / ".join(map(str, tanks))]
        for name in shown:
            for stage in stages(result):
                scores = [result[stage][part]["methods"][name]["ports"][port] for part in SETS]
                cells.append(pair([score["found_20_100"] for score in scores]))
        rows.append(cells)
    return table(header, rows)


def readers(result: dict) -> list[str]:
    if "readers" not in result:
        return []
    found = result["readers"]
    crops = found["crops"]
    lead = (
        "A vision-language model judged, in two separate runs and without the method name, the "
        "boxes of all methods that match no listed tank, up to 100 wrong boxes per 100 km². A "
        "box that both runs call a tank is not counted as wrong. The "
        f"{sum(crops.values())} pictures hold {crops.get('box', 0)} boxes, "
        f"{crops.get('tank', 0)} known tanks and {crops.get('empty', 0)} empty places. The two "
        f"runs agree on {number(found['agreement'])}% of the pictures, kappa {found['kappa']:.2f}."
    )
    controls = [
        [f"run {name}", number(one["known_tanks_yes"]), number(one["empty_places_yes"])]
        for name, one in found["readers"].items()
    ]
    boxes = [
        [shown, found["boxes"][name]["judged"], found["boxes"][name]["tanks"]]
        for name, shown in names(result).items()
    ]
    return [
        lead,
        table(["run", "known tanks called a tank, %", "empty places, %"], controls),
        table(["method", "boxes judged", "called a tank by both runs"], boxes),
    ]


def at_tune_cut_off() -> list[str]:
    """The result at the cut-off of the demo, none before the demo holds it."""
    stored = read(PAGE_NUMBERS)
    if stored is None or "test" not in stored:
        return []
    test = stored["test"]
    return [
        f"At the score cut-off {test['cut']:.3f}, set on Tianjin for {test['budget']} wrong boxes "
        f"per 100 km², {test['found']} of {test['tanks']} tanks are found with "
        f"{test['wrong_per_100_km2']:.1f} wrong boxes per 100 km², before the judgement."
    ]


def section(path: Path | None = None) -> list[str]:
    """The parts of the experiment page, none without a result."""
    result = read(path)
    if result is None:
        return []
    caption = (
        "Share of tanks found on unseen ports against allowed wrong boxes, log scale. Per port: "
        "after the label check, before the judgement."
    )
    parts = ["## Test on unseen ports", f"![test]({IMAGES}/{PICTURE})\n{caption}", images(result)]
    parts += at_tune_cut_off()
    parts += readers(result)
    for stage in stages(result):
        parts += [f"### Found {STAGES[stage]}", methods(result, stage)]
    parts += [
        "### Difference to the ring search",
        "Average of three minus ring search, percentage points, with the 95% paired bootstrap "
        "interval over ports.",
        differences(result),
        "### Targets",
        "Fixed before the test: at least 8 of 10 tanks found, and at least 10 points more than "
        "the ring search.",
        targets(result),
        "### Per port",
        "Found 20-100, each port at its own cut-off.",
        ports(result),
    ]
    return parts


def curve_panel(axis, result: dict) -> None:
    drawn = [
        (exam.FINDER, FINDER_NAME, pictures.RESERVED[HELD_FINDER], 2.0),
        (exam.RING, exam.RING, figures.GREY, 0.8),
    ]
    for name, label, colour, width in drawn:
        for stage, line in zip(stages(result), ("-", "--"), strict=False):
            curve = result[stage][SETS[0]]["methods"][name]["found_curve"]
            values = [np.nan if value is None else value for value in curve]
            text = f"{label}, {STAGES[stage]}" if "after" in result else label
            axis.plot(CURVE_BUDGETS, values, color=colour, lw=width, ls=line, label=text)
    axis.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    axis.set_xticks(ticks, ticks)
    axis.minorticks_off()
    axis.set_ylim(0, 100)
    axis.grid(axis="y", color=figures.PALE, lw=0.6)
    axis.set_title(f"Tanks found on unseen ports, {counts(result)[0]} tanks", fontsize=10)
    axis.set_ylabel("tanks found, %")
    axis.set_xlabel("wrong boxes per 100 km²")


def port_scores(result: dict) -> list[tuple[str, float, float]]:
    scored = result["before"][SETS[0]]["methods"]
    finder, ring = (scored[name]["ports"] for name in (exam.FINDER, exam.RING))
    rows = [
        (f"{port} ({one['tanks']})", one["found_20_100"], ring[port]["found_20_100"])
        for port, one in finder.items()
        if one["tanks"]
    ]
    return sorted(rows, key=lambda row: -row[1])


def port_panel(axis, rows: list[tuple[str, float, float]]) -> None:
    places = np.arange(len(rows))
    labels, finder, ring = zip(*rows, strict=True)
    axis.barh(places - 0.2, finder, height=0.4, color=pictures.RESERVED[HELD_FINDER])
    axis.barh(places + 0.2, ring, height=0.4, color=figures.GREY)
    axis.set_yticks(places, labels, fontsize=8)
    axis.tick_params(axis="y", colors=figures.INK, length=0)
    axis.tick_params(axis="x", labelsize=8)
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_title("Per port, found 20-100 (tanks)", fontsize=10)
    axis.set_xlabel("tanks found, %")


def picture(result: dict, path: Path) -> None:
    figures.style()
    rows = port_scores(result)
    heights = [3.4, 0.8 + 0.24 * len(rows)]
    figure = pictures.plt.figure(figsize=(pictures.WIDTH, sum(heights)), layout="constrained")
    curves, bars = figure.subplots(2, 1, height_ratios=heights)
    curve_panel(curves, result)
    port_panel(bars, rows)
    curves.legend(loc="center right", fontsize=8)
    pictures.save(figure, path)


def draw(folder: Path, path: Path | None = None) -> None:
    result = read(path)
    if result is not None:
        picture(result, folder / PICTURE)


def held_out(run: str) -> dict:
    return json.loads((RECORDS / f"{run}.json").read_text())["held_out"]


def readme(result: dict, finder: str = HELD_FINDER) -> str:
    """The proposed results block of the README."""
    held = [held_out(finder), held_out(HELD_RING)]
    rows = [
        [
            "Ports left out of training, in turn",
            f"{held[0]['tanks']:,}",
            *[pair([one[f"found_{budget}"] for budget in BUDGETS]) for one in held],
        ]
    ]
    wanted = [("before", part) for part in SETS]
    wanted += [("after", SETS[0])] if "after" in result else []
    labels = {
        ("before", SETS[0]): "Unseen ports, after the label check",
        ("before", SETS[1]): "Unseen ports, all mapped tanks",
        ("after", SETS[0]): "Unseen ports, after the label check and the judgement of boxes",
    }
    for stage, part in wanted:
        scores = result[stage][part]["methods"]
        rows.append(
            [
                labels[stage, part],
                f"{scores[exam.FINDER]['tanks']:,}",
                *[
                    pair([scores[name][f"found_{budget}"] for budget in BUDGETS])
                    for name in (exam.FINDER, exam.RING)
                ],
            ]
        )
    lead = (
        "The finder is the average of three trained models and is compared with a ring search "
        "that needs no training. The table gives the share in % of tanks at least 20 m wide that "
        "each finds at 20 / 50 / 100 wrong boxes per 100 km². The test on "
        f"{result['images']['used']} images of unseen ports was run once; all numbers are in "
        "[docs/experiments.md](docs/experiments.md)."
    )
    header = ["Ports", "Tanks", "Finder, 20 / 50 / 100", "Ring search, 20 / 50 / 100"]
    return f"{lead}\n\n{table(header, rows)}"


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, help="result of tanks.exam, the test by default")
    parser.add_argument("--out", type=Path, help="folder for a preview of section and picture")
    parser.add_argument("--readme", action="store_true", help="print the README block")
    parser.add_argument("--finder", default=HELD_FINDER, help="held-out record of the finder")
    options = parser.parse_args(arguments)
    result = read(options.result)
    if result is None:
        raise SystemExit("there is no result")
    if options.readme:
        print(readme(result, options.finder))
    if options.out:
        options.out.mkdir(parents=True, exist_ok=True)
        draw(options.out, options.result)
        page = "\n\n".join(section(options.result)) + "\n"
        (options.out / "section.md").write_text(page)


if __name__ == "__main__":
    main()
