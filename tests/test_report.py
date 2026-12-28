import copy
import json
import re

import numpy as np
import pandas as pd
import pytest

from tanks import compare, dataset, exam_report, held, pictures, report, score, scoring


def scene(rows):
    return pd.DataFrame(rows, columns=["row", "col", "radius", "counts"])


def found(rows):
    return pd.DataFrame(rows, columns=["row", "col", "radius", "score"])


def test_pairs_give_each_tank_the_find_that_score_match_gives_it():
    tanks = scene([(0, 0, 30, True), (0, 100, 30, True), (500, 500, 30, False)])
    finds = found([(0, 2, 30, 0.4), (0, 1, 30, 0.9), (0, 110, 30, 0.7), (900, 900, 30, 0.8)])
    taken = scoring.pairs(tanks, finds)
    hits, _ = score.match(tanks, finds)
    assert taken.tolist() == [1, 2, -1]
    assert finds["score"].to_numpy()[taken[:2]].tolist() == hits.tolist()


def test_average_precision_counts_missed_tanks_and_wrong_boxes():
    hits = np.array([0.9, 0.5, np.nan, np.nan])
    wrong = np.array([0.7])
    assert scoring.average_precision(hits, wrong) == pytest.approx((1 + 2 / 3) / 4)


def test_precision_and_recall_count_boxes_from_the_fixed_score_up():
    hits = np.array([0.9, 0.5, 0.2, np.nan])
    wrong = np.array([0.5, 0.1])
    assert scoring.at_score(hits, wrong, 0.5) == (pytest.approx(2 / 3), 0.5)


def test_precision_is_empty_without_boxes():
    assert scoring.at_score(np.array([np.nan]), np.empty(0), 0.5) == (None, 0.0)


def test_apart_keeps_the_same_boxes_as_dataset_stand_apart():
    seed = np.random.default_rng(1)
    corner = seed.uniform(0, 600, (300, 2))
    size = seed.uniform(20, 80, 300)
    boxes = np.column_stack([corner, corner + size[:, None]])
    scores = seed.uniform(size=300)
    expected = np.sort(dataset.stand_apart(boxes, scores))
    assert scoring.apart(boxes, scores).tolist() == expected.tolist()


def test_size_bins_split_counted_tanks_by_diameter_in_metres():
    diameters = np.array([20.0, 29.9, 30.0, 49.9, 50.0, 90.0])
    seen = np.array([True, False, True, True, False, True])
    assert scoring.by_size(diameters, seen) == {
        "20-30 m": {"tanks": 2, "found": 50.0},
        "30-50 m": {"tanks": 2, "found": 100.0},
        "over 50 m": {"tanks": 2, "found": 50.0},
    }


def test_every_run_of_the_results_table_has_a_record():
    listed = pd.read_csv(report.ROOT / "results" / "experiments.csv")["run"]
    assert set(listed) <= {record["run"] for record in report.read_records()}


@pytest.mark.parametrize("record", report.read_records(), ids=lambda record: record["run"])
def test_epochs_in_a_record_agree_with_its_training_table(record):
    if not record["settings"].get("epochs_run"):
        return
    history = report.history(record)
    assert len(history) == record["settings"]["epochs_run"]
    assert history["map_50_95"].idxmax() + 1 == record["settings"]["best_epoch"]


def test_the_results_table_holds_the_mean_of_each_recipe():
    table = pd.read_csv(report.ROOT / "results" / "experiments.csv", index_col="run")
    groups = dict(pictures.groups(full_runs()))
    for name in table.index:
        members = groups[name]
        for port in ("tianjin", "rotterdam"):
            for budget in (20, 100):
                shares = [m["scores"]["ports"][port][f"found_{budget}"] for m in members]
                assert abs(np.mean(shares) - table.loc[name, f"{port}_{budget}"]) <= 0.5


README_LABELS = {
    "Unseen ports, after the label check and the judgement of boxes": "Unseen ports, boxes judged",
    "Unseen ports, after the label check": "Unseen ports",
}


def test_the_readme_table_holds_the_scores_of_the_records():
    text = (report.ROOT / "README.md").read_text()
    rows = [line for line in text.splitlines() if re.match(r"\| (Ports left|Unseen ports)", line)]
    block = exam_report.readme(exam_report.read())
    for long, short in README_LABELS.items():
        block = block.replace(f"| {long} |", f"| {short} |")
    assert len(rows) == 4
    assert not [row for row in rows if row not in block.splitlines()]


def test_the_committed_log_is_what_the_records_give():
    log = report.PAGE.read_text()
    assert report.render(report.read_records()) == log


def test_records_are_plain_json():
    for path in sorted((report.ROOT / "experiments").glob("*.json")):
        json.loads(path.read_text())


def added_run() -> dict:
    record = copy.deepcopy(next(r for r in report.read_records() if r["run"] == "iceye"))
    record.pop("group", None)
    record |= {"run": "made_up_run", "fold": "A", "gpu": "NVIDIA T4 (Kaggle)", "order": 99}
    record["settings"] |= {"seed": 1, "empty_share": 0.2}
    record["history"] = report.history({"run": "iceye"}).to_dict("records")
    return record


def row(page: str, start: str) -> str:
    return next(line for line in page.splitlines() if line.startswith(start))


def test_a_new_record_alone_adds_a_row_and_a_column_for_each_setting_that_differs():
    records = [*report.read_records(), added_run()]
    page = report.render(records)
    header = next(line for line in page.splitlines() if "learning rate |" in line)
    for column in ("seeds", "held-out half", "GPU", "share of empty tiles"):
        assert f" {column} " in header
    assert "batch" not in header
    assert page.count("| made_up_run |") == 6


def test_a_run_without_scores_or_history_still_renders():
    record = {"run": "bare", "satellites": ["ICEYE"], "settings": {}}
    page = report.render([*report.read_records(), record])
    assert "| bare |" in page


def test_the_page_is_short_and_has_no_lists():
    records = report.read_records()
    lines = report.render(records).splitlines()
    test_lines = "\n".join(exam_report.section()).splitlines()
    assert len(lines) - len(test_lines) <= 110 + 8 * len(pictures.groups(records))
    assert not [line for line in lines if line.startswith(("- ", "* "))]


def test_learning_rates_are_written_in_short_form():
    assert [report.rate(value) for value in (1e-4, 3e-5, None)] == ["1e-4", "3e-5", None]


def test_precision_curve_keeps_the_best_precision_from_each_recall_up():
    hits = np.array([0.9, 0.5, np.nan, np.nan])
    curve = scoring.precision_curve(hits, np.array([0.7]))
    assert [curve[0], curve[24], curve[25], curve[49], curve[50]] == [100, 100, 66.7, 66.7, None]


def test_best_window_takes_the_most_counted_tanks_and_the_first_on_a_tie():
    tanks = pd.DataFrame(
        {
            "scene": ["a"] * 4,
            "row": [10, 20, 510, 520],
            "col": [10, 20, 510, 520],
            "counts": [True] * 4,
        }
    )
    assert report.best_window(tanks, 100, 100) == (2, "a", 0, 0)


def test_judged_boxes_are_found_missed_or_wrong_above_the_cut_off():
    tanks = scene([(50, 50, 10, True), (50, 200, 10, True), (50, 400, 10, False)])
    finds = found([(50, 50, 10, 0.9), (50, 400, 10, 0.8), (300, 300, 10, 0.7), (50, 200, 10, 0.1)])
    finds = finds.assign(left=1.0, top=2.0, right=3.0, bottom=4.0)
    kinds = report.judged(tanks, finds, 0.5)["kind"].tolist()
    assert kinds == ["found", "found, not counted", "missed", "wrong"]


def test_each_run_has_one_colour_and_a_new_run_gets_its_own():
    records = [*full_runs(), added_run()]
    paint = pictures.colours(records)
    assert len(set(paint.values())) == len(pictures.groups(records))


def test_every_picture_of_the_page_exists_and_is_small():
    names = re.findall(r"\]\(([\w/]+\.png)\)", report.PAGE.read_text())
    assert len(names) == 10 + report.exam_report.exam.RESULT.exists()
    for name in names:
        assert (report.DOCS / name).stat().st_size < 500_000


def test_the_roof_record_is_not_taken_for_a_detector_run():
    assert all("models" not in record for record in report.read_records())


def test_the_roof_table_gives_each_checked_model_its_scores():
    rows = report.roof_section(report.read_roof())[-2].splitlines()
    assert rows[2:] == [
        "| rule | 42.5 | 58.1 | 3.4 | 0.84 |",
        "| ResNet-18 | 66.2 | 0.0 | 0.0 | 0.31 |",
        "| rule + ResNet-18 | 69.7 | 62.3 | 3.4 | 0.79 |",
    ]


def seeds() -> list[dict]:
    first = next(r for r in report.read_records() if r["run"] == "iceye")
    records = []
    for seed, shift in enumerate((0.0, 2.0, 4.0)):
        record = copy.deepcopy(first)
        record.pop("group", None)
        record["run"] = "made_up" if not seed else f"made_up_seed_{seed}"
        record["settings"]["seed"] = seed
        record["history"] = report.history(first).to_dict("records")
        for port in record["scores"]["ports"].values():
            port["found_curve"] = [min(share + shift, 100) for share in port["found_curve"]]
        for group in record["scores"]["by_diameter"].values():
            group["found"] = 70.0 + shift
        records.append(record)
    return records


def drawn(monkeypatch, tmp_path, draw, *arguments):
    figures = []
    monkeypatch.setattr(pictures, "save", lambda figure, path: figures.append(figure))
    draw(*arguments, tmp_path / "picture.png")
    return figures[0]


def test_runs_that_differ_only_in_the_seed_form_one_group_with_one_colour():
    other = added_run()
    grouped = pictures.groups([*seeds(), other])
    assert [(name, len(members)) for name, members in grouped] == [
        ("made_up", 3),
        ("made_up_run", 1),
    ]
    paint = pictures.colours([*seeds(), other])
    assert len({paint[r["run"]] for r in seeds()}) == 1
    assert paint["made_up_run"] != paint["made_up"]


def test_a_group_field_joins_runs_that_differ_in_more_than_the_seed():
    other = added_run() | {"group": "made_up"}
    records = [seeds()[0] | {"group": "made_up"}, other]
    assert [(name, len(members)) for name, members in pictures.groups(records)] == [("made_up", 2)]


def test_the_curve_of_a_group_is_the_mean_with_one_thin_line_per_run(monkeypatch, tmp_path):
    figure = drawn(monkeypatch, tmp_path, pictures.found, seeds(), report.CURVE_BUDGETS)
    lines = figure.axes[0].get_lines()
    thick = [line for line in lines if line.get_linewidth() == 2]
    assert len(thick) == 1 and len([line for line in lines if line.get_linewidth() < 1]) == 3
    first = seeds()[0]["scores"]["ports"]["tianjin"]["found_curve"][0]
    assert thick[0].get_ydata()[0] == pytest.approx(first + 2)


def test_the_bar_of_a_group_is_the_mean_with_one_dot_per_run(monkeypatch, tmp_path):
    figure = drawn(monkeypatch, tmp_path, pictures.by_diameter, seeds())
    axis = figure.axes[0]
    assert [bar.get_width() for bar in axis.patches] == [72.0]
    assert sorted(x for x, _ in axis.collections[0].get_offsets()) == [70.0, 72.0, 74.0]


def test_the_example_pictures_keep_the_named_run():
    assert report.EXAMPLE_RUN == "iceye_umbra_more_labels"


def test_the_table_shows_hardware_differences_as_columns():
    page = report.render(report.read_records())
    header = next(line for line in page.splitlines() if "learning rate |" in line)
    for column in ("GPU", "mixed precision", "data workers", "Python"):
        assert f" {column} " in header


def shares(members: list[dict], port: str, key: str) -> list[float]:
    return [member["scores"]["ports"][port][key] for member in members]


def test_a_recipe_row_gives_the_mean_the_range_and_the_number_of_seeds():
    members = dict(pictures.groups(report.read_records()))["iceye"]
    values = shares(members, "tianjin", "found_20_100")
    cell = f"{np.mean(values):.1f} ({min(values):.1f}-{max(values):.1f})"
    line = row(report.render(report.read_records()), "| iceye | 3 |")
    assert cell in line


def test_the_configuration_row_lists_the_settings_that_differ_between_seeds():
    page = report.render(report.read_records())
    line = row(page.split("## Configuration")[1], "| iceye | 0, 1, 2 |")
    for cell in ("2175, 2190", "6, 3", "NVIDIA A10G (Modal), NVIDIA T4 (Kaggle)", "bf16, fp16"):
        assert f"| {cell} |" in line


def full_runs() -> list[dict]:
    return [r for r in report.read_records() if not r.get("halves")]


def test_runs_on_halves_have_their_own_tables_above_the_others():
    page = report.render(report.read_records())
    above, below = page.split("## Runs trained on all training ports")
    assert "| base | 3 |" in above and "| flip | 3 |" in above
    assert "| base |" not in below and "| iceye |" not in above


def test_the_held_out_row_gives_the_mean_of_the_seeds():
    members = dict(held.recipes(report.read_records()))["base"]
    values = [m["held_out"]["found_20_100"] for m in members]
    cell = f"{np.mean(values):.1f} ({min(values):.1f}-{max(values):.1f})"
    assert cell in row(report.render(report.read_records()), "| base | 3 |")


def test_the_held_out_scores_agree_with_the_runner_tables():
    records = {r["run"]: r for r in report.read_records()}
    scores = records["base"]["held_out"]
    assert [scores[f"found_{k}"] for k in (20, 50, 100)] == [87.3, 91.5, 93.0]
    assert records["flip_seed_2"]["held_out"]["compared"]["20-100"]["difference"] == -0.28


def test_each_half_of_a_run_is_one_training_curve():
    halves = [r for r in report.read_records() if r.get("halves")]
    models = held.models(halves)
    trained = [r for r in halves if (report.ROOT / "results/training" / f"{r['run']}.csv").exists()]
    assert len(models) == 2 * len(trained)
    for model in models:
        base = next(r for r in halves if r["run"] == model["run"].split(" half ")[0])
        stats = base["half_runs"][model["half"]]
        epochs = report.history(model)
        assert len(epochs) == stats["epochs_run"]
        assert epochs["map_50_95"].idxmax() + 1 == stats["best_epoch"]


def test_every_new_recipe_has_its_own_reserved_colour():
    paint = list(pictures.RESERVED.values())
    assert len(set(paint)) == len(paint) == 19


def held_run(name: str, group: str, version: int) -> dict:
    return {"run": name, "group": group, "label_version": version, "held_out": {}}


def test_the_label_note_names_the_recipes_trained_on_version_3():
    records = [
        held_run("base", "base", 2),
        held_run("relabel", "relabel", 3),
        held_run("relabel_seed_1", "relabel", 3),
    ]

    note = report.trained_with(records)

    assert note == "The models were trained with version 2, except relabel, trained with version 3."


def test_the_label_note_names_no_exception_without_such_a_run():
    records = [held_run("base", "base", 2)]

    assert report.trained_with(records) == "The models were trained with version 2."


def test_every_trained_run_states_the_label_version_it_was_trained_with():
    assert all(r["label_version"] in (1, 2, 3) for r in report.read_records() if r["satellites"])


def test_the_page_states_both_label_versions():
    page = report.render(report.read_records())
    assert page.count(report.trained_on(full_runs())) == 1
    assert "### Labels version 1 and 2" in page


def test_a_run_on_new_labels_adds_the_label_version_column():
    record = added_run() | {"label_version": 2, "group": "made_up"}
    page = report.render([*report.read_records(), record])
    older = page.split("## Runs trained on all training ports")[1]
    assert "trained with labels version" not in older
    assert " labels version |" in row(page.split("## Configuration")[1], "| run | seeds |")


def test_dropping_unreachable_finds_leaves_the_held_out_scores_as_they_are():
    seed = np.random.default_rng(2)
    places = pd.DataFrame(
        {"scene": ["a", "b"], "port": ["A", "B"], "area_km2": [1.0, 1.5], "role": "train"}
    )
    tanks = pd.concat(
        [scene([(100 * k, 0, 10, True) for k in range(20)]).assign(scene=name) for name in "ab"]
    )
    rows = seed.integers(0, 40, 600) * 50
    found_boxes = found(np.column_stack([rows, np.zeros(600), np.full(600, 10), seed.random(600)]))
    found_boxes = found_boxes.assign(scene=np.repeat(["a", "b"], 300))
    kept = held.reachable(places, tanks, found_boxes)
    assert len(kept) < len(found_boxes)
    whole = held.held_scores(places, tanks, found_boxes)
    assert held.held_scores(places, tanks, kept) == whole
    first = compare.by_port(places, tanks, found_boxes)
    second = compare.by_port(places, tanks, kept)
    assert np.allclose(compare.shares(first[:1] * 2), compare.shares(second[:1] * 2))


def test_the_average_of_the_seeds_is_the_partner_of_a_run_that_combines_them():
    records = report.read_records()
    combined = next(r for r in records if r["run"] == "mean_of_three")
    names = [other["run"] for other in held.partners(combined, records)]
    assert names == ["base", "base_seed_1", "base_seed_2"]


def test_the_difference_of_a_combined_run_names_the_average_of_the_seeds():
    page = report.render(report.read_records())
    line = row(page, "| mean_of_three | average of 0, 1, 2 |")
    assert "+0.85 (0.35 to 1.48)" in line
    assert "| mean_of_three | 3 combined |" in page


def test_a_run_without_training_has_one_set_of_development_finds():
    record = {"volume_name": "simple", "satellites": [], "halves": [0, 1]}
    assert held.path(record, 1, "train").name == "finds_simple_fold1_train.csv"
    assert held.path(record, 1, "tune").name == "finds_simple_tune.csv"


def test_the_ring_search_is_a_held_out_row_without_seeds_or_settings():
    page = report.render(report.read_records())
    above = page.split("## Runs trained on all training ports")[0]
    assert "| ring search | - |" in above
    assert "| ring search | plain" not in above


def test_the_held_out_settings_give_the_mixed_precision_of_each_recipe():
    page = report.render(report.read_records())
    lines = page.split("Settings per model.")[1].splitlines()
    assert "| mixed precision |" in next(line for line in lines if line.startswith("| run |"))
    assert "| bf16 |" in next(line for line in lines if line.startswith("| frozen |"))


def seeded(run, group, seed, against=None) -> dict:
    record = {"run": run, "group": group, "settings": {"seed": seed}}
    return record | ({"compare_with": against} if against else {})


def test_each_seed_of_a_recipe_names_its_own_base():
    records = [
        seeded("base", "base", 0),
        seeded("base_seed_1", "base", 1),
        seeded("base_ibm_seed_1", "base_ibm", 1),
        seeded("new", "new", 0, "base"),
        seeded("new_seed_1", "new", 1, "base_ibm"),
    ]
    names = [[o["run"] for o in held.partners(record, records)] for record in records[-2:]]
    assert names == [["base"], ["base_ibm_seed_1"]]


def test_a_named_base_without_that_seed_is_an_error():
    records = [seeded("base", "base", 0), seeded("new_seed_1", "new", 1, "base")]
    with pytest.raises(ValueError, match="new_seed_1"):
        held.partners(records[1], records)


def test_the_difference_table_names_the_base_of_each_row():
    page = report.render(report.read_records())
    assert "| run | seed | base | 20 |" in page
    assert "| frozen | 0 | base |" in page
    assert "| mean_of_three | average of 0, 1, 2 | base |" in page


def test_the_held_out_settings_give_the_batch_and_the_accumulation_steps():
    page = report.render(report.read_records())
    header = row(page.split("Settings per model.")[1], "| run |")
    assert "| batch size | accumulation steps |" in header


def test_a_recipe_with_unrecorded_minutes_says_how_many_models_have_them():
    records = [copy.deepcopy(r) for r in report.read_records() if r["run"] == "frozen"]
    del records[0]["half_runs"][0]["training_minutes"]
    assert "Minutes of frozen are of 1 of its 2 models." in held.settings(records)[0]


def test_each_panel_shows_a_run_against_the_mean_of_its_bases():
    curve = {"found_curve": [10.0, 20.0]}
    records = [
        seeded("ring", "ring", 0) | {"held_out": curve},
        seeded("base", "base", 0) | {"held_out": curve},
        seeded("base_ibm_seed_1", "base_ibm", 1) | {"held_out": {"found_curve": [30.0, 40.0]}},
        seeded("new", "new", 0, "base") | {"held_out": curve},
        seeded("new_seed_1", "new", 1, "base_ibm") | {"held_out": curve},
    ]
    shown = {name: (bases, found) for name, _, bases, found in pictures.panels(records)}
    assert sorted(shown) == ["base_ibm", "new", "ring"]
    assert shown["base_ibm"] == (["base"], [[10.0, 20.0]])
    assert shown["new"] == (["base", "base_ibm"], [[10.0, 20.0], [30.0, 40.0]])


def test_every_recipe_of_three_seeds_with_a_base_has_the_mean_of_the_seeds():
    for name, members in held.recipes(report.read_records()):
        if len(members) == 3 and all("compare_with" in m for m in members):
            first = next(m for m in members if m["settings"]["seed"] == 0)
            mean = first["held_out"]["mean_of_seeds"]
            expected = np.mean([m["held_out"]["compared"]["20-100"]["difference"] for m in members])
            assert mean["20-100"]["difference"] == pytest.approx(expected, abs=0.02), name


def test_the_difference_table_has_a_row_for_the_mean_of_the_seeds():
    page = report.render(report.read_records())
    assert "| flip | mean of 3 seeds | base | " in page
    assert "one bootstrap" in page


def test_two_seeds_give_no_mean():
    records = [r for r in report.read_records() if r.get("group") == "flip"][:2]
    assert held.seed_mean(records, report.read_records(), None, None) == {}


def test_seeds_on_different_machines_have_their_own_settings_rows():
    records = [copy.deepcopy(r) for r in report.read_records() if r.get("group") == "flip"]
    records[1]["gpu"] = records[2]["gpu"] = "NVIDIA L4 (IBM)"
    records[1]["settings"]["batch_size"] = records[2]["settings"]["batch_size"] = 8
    rows = held.settings(records)[1].splitlines()
    assert row("\n".join(rows), "| flip, seed 0 |").endswith(
        "| NVIDIA T4 (Kaggle) | fp16 | 16 | 1 |"
    )
    assert row("\n".join(rows), "| flip, seeds 1, 2 |").endswith(
        "| NVIDIA L4 (IBM) | fp16 | 8 | 1 |"
    )


def test_only_the_first_seed_of_a_group_carries_the_mean_of_the_seeds():
    records = report.read_records()
    carried = {r["run"]: held.seed_group(r, records) for r in records if r.get("halves")}
    assert [r["run"] for r in carried["flip"]] == ["flip", "flip_seed_1", "flip_seed_2"]
    assert carried["flip_seed_1"] == carried["mean_of_three"] == []


def test_the_averaged_l4_seeds_are_compared_with_the_average_of_base_ibm():
    records = report.read_records()
    combined = next(r for r in records if r["run"] == "mean_of_three_ibm")
    names = [other["run"] for other in held.partners(combined, records)]
    assert names == ["base_ibm", "base_ibm_seed_1", "base_ibm_seed_2"]
    assert "| mean_of_three_ibm | average of 0, 1, 2 | base_ibm |" in report.render(records)


def test_a_panel_with_two_bases_breaks_its_title():
    assert pictures.panel_title("new", ["base"]) == "new against base"
    assert pictures.panel_title("new", ["base", "base_ibm"]) == "new\nagainst base, base_ibm"


def test_a_balanced_run_states_its_tiles_per_satellite():
    records = [copy.deepcopy(r) for r in report.read_records() if r.get("group") == "base_ibm"]
    for record in records:
        for part, (tiles, iceye) in zip(record["half_runs"], ((100, 50), (81, 40)), strict=True):
            part["tiles"], part["iceye_tiles"] = tiles, iceye
    cells = row(held.settings(records)[1], "| base_ibm |").split(" | ")
    assert cells[4] == "100, 81 (ICEYE 50, 40; Umbra 50, 41)"


def test_balanced_has_a_reserved_colour():
    assert pictures.RESERVED["balanced"] == "#9aab00"


def test_iceye_stage_has_a_reserved_colour():
    assert pictures.RESERVED["iceye_stage"] == "#c400c4"


def test_the_final_runs_are_the_weights_of_the_choice():
    choice = json.loads((report.RECORDS / "final" / "choice.json").read_text())
    records = {record["run"]: record for record in report.read_records()}

    members = [records[name] for name in ("final", "final_seed_1", "final_seed_2")]

    weights = choice["weights"].values()
    assert [m["settings"]["seed"] for m in members] == [w["seed"] for w in weights]
    assert [m["weights_sha256"] for m in members] == [w["sha256"] for w in weights]
    assert {m["training_images"] for m in members} == {choice["training"]["images"]}
    assert records["final_mean_of_three"]["weights_of"] == "final, final_seed_1, final_seed_2"


def test_an_average_of_full_runs_states_how_many_models_it_combines():
    page = report.render(report.read_records())

    below = page.split("## Runs trained on all training ports")[1]

    assert "| final_mean_of_three | 3 combined |" in below
