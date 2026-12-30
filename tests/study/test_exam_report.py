import json

import pytest

from study import exam, exam_report, report
from study.scoring import CURVE_BUDGETS

SEEDS = ["s0", "s1", "s2"]
METHODS = ["finder", *SEEDS, "ring search"]


def scores(tanks, share):
    found = dict.fromkeys(exam.FOUND, share)
    return {"tanks": tanks} | found | {"average_precision": share}


def block(tanks, finder, ring):
    methods = {}
    for name in METHODS:
        share = ring if name == "ring search" else finder
        methods[name] = scores(tanks, share) | {
            "tanks_20_30_m": scores(3, share),
            "ports": {"Durban": scores(tanks, share), "Malta": scores(0, None)},
            "found_curve": [share] * len(CURVE_BUDGETS),
        }
    difference = {"ring search": ring, "finder": finder, "difference": finder - ring}
    difference |= {"low": finder - ring - 1, "high": finder - ring + 1}
    rows = dict.fromkeys(exam.KEYS, difference)
    return {
        "methods": methods,
        "finder_minus_ring_search": rows,
        "targets": exam.targets(rows),
    }


def made_up():
    sets = {"after_label_check": block(294, 91.0, 7.0), "all_mapped": block(338, 79.0, 6.0)}
    reader = {"known_tanks_yes": 97.0, "empty_places_yes": 1.0}
    return {
        "seeds": SEEDS,
        "images": {
            "of": 33,
            "used": 18,
            "without_certain_alignment": 12,
            "left_out_by_readers": 3,
        },
        "before": sets,
        "after": {"after_label_check": block(294, 93.0, 9.0), "all_mapped": sets["all_mapped"]},
        "readers": {
            "crops": {"box": 40, "tank": 20, "empty": 20},
            "readers": {"a": reader, "b": reader},
            "agreement": 95.0,
            "kappa": 0.9,
            "boxes": {name: {"judged": 8, "tanks": 2} for name in METHODS},
        },
    }


@pytest.fixture
def result(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(made_up()))
    monkeypatch.setattr(exam, "RESULT", path)
    return path


def test_the_page_states_the_result_at_the_cut_off_of_the_tune_port(result, tmp_path, monkeypatch):
    numbers = tmp_path / "last.json"
    test = {"images": 18, "tanks": 294, "found": 240, "wrong_per_100_km2": 20.0}
    numbers.write_text(json.dumps({"test": test | {"cut": 0.5, "budget": 100}}))
    monkeypatch.setattr(exam_report, "PAGE_NUMBERS", numbers)

    assert (
        "At the score cut-off 0.500, set on Tianjin for 100 wrong boxes per 100 km², 240 of 294 "
        "tanks are found with 20.0 wrong boxes per 100 km², before the judgement."
    ) in exam_report.section()


def test_without_the_numbers_of_the_demo_the_line_is_left_out(result, tmp_path, monkeypatch):
    monkeypatch.setattr(exam_report, "PAGE_NUMBERS", tmp_path / "none.json")

    assert "score cut-off" not in "\n".join(exam_report.section())


def test_without_a_result_nothing_is_added_or_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "RESULT", tmp_path / "none.json")
    records = report.read_records()
    assert exam_report.section() == []
    exam_report.draw(tmp_path)
    assert not list(tmp_path.iterdir())
    assert "## Test on unseen ports" not in report.render(records)


def test_the_page_states_images_both_tank_sets_and_the_targets(result):
    page = report.render(report.read_records())
    section = page.split("## Test on unseen ports")[1].split("## Benchmarks")[0]
    assert "Test images: 33. Used: 18. Left out without a certain alignment: 12." in section
    assert "| average of three | 91.0 / 79.0 |" in section
    assert "| seed 3 |" in section
    assert "| 8 of 10 tanks found | before the judgement | yes / no |" in section
    assert "+84.0 (83.0 to 85.0)" in section
    assert "| Malta | 0 / 0 | - / - |" in section
    assert "kappa 0.90" in section
    assert "A vision-language model judged, in two separate runs" in section
    assert "| run a |" in section and "| run b |" in section
    assert "reader" not in section.lower()


def test_a_result_without_readers_has_no_judgement(result):
    record = made_up()
    del record["after"], record["readers"]
    result.write_text(json.dumps(record))
    text = "\n".join(exam_report.section())
    assert "vision-language" not in text and "after the judgement" not in text


def test_the_picture_is_drawn_and_small(result, tmp_path):
    exam_report.draw(tmp_path)
    assert 0 < (tmp_path / "test.png").stat().st_size < 500_000


def test_the_readme_block_takes_held_out_and_test_numbers(result):
    block = exam_report.readme(made_up())
    held = exam_report.held_out("mean_of_three")
    assert f"| {held['found_20']:.1f} / {held['found_50']:.1f} / " in block
    assert (
        "| Unseen ports, all mapped tanks | 338 | 79.0 / 79.0 / 79.0 | 6.0 / 6.0 / 6.0 |" in block
    )
    assert block.count("\n| ") == 6
