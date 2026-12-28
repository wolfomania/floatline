import json

import numpy as np
import pytest

from page import build

INSET = 1.5


def tank(radius, wall, before, after):
    return {"radius": radius, "wall": wall, "2024": {"roof": before}, "2026": {"roof": after}}


def litres(radius, height):
    return np.pi * (radius - INSET) ** 2 * height * 1000


def test_numbers_give_the_count_and_one_tank_on_both_dates():
    tanks = {"a": tank(11.5, 20, 10, 5), "b": tank(21.5, 20, None, 10)}

    numbers = build.numbers(tanks, "a", 20.4)

    assert numbers["count"] == 2
    assert numbers["wall"] == 20
    assert numbers["laser_wall"] == 20.4
    assert numbers["2024"] == {"roof": 10, "share": 0.5, "litres": pytest.approx(litres(11.5, 10))}
    assert numbers["2026"] == {"roof": 5, "share": 0.25, "litres": pytest.approx(litres(11.5, 5))}


def test_the_page_data_holds_no_total_of_the_port():
    story = json.loads((build.ASSETS / "story.json").read_text())

    assert "totals" not in story
    assert not {"stored", "room", "before", "after"} & set(story["numbers"])


def test_fixed_roofs_leave_every_total_and_are_counted_once():
    tanks = {"a": tank(11.5, 20, 10, 5), "b": tank(21.5, 20, None, 10)}

    kept, excluded = build.without_fixed(tanks, {"b", "unread"})

    assert excluded == 1
    assert kept["b"]["2026"]["roof"] is None
    assert build.numbers(kept, "a", 20.4)["count"] == 1
    assert tanks["b"]["2026"]["roof"] == 10


def test_stamp_puts_one_version_on_every_link():
    html = '<link href="style.css?v=old"><script src="app.js?v=0"></script>'

    assert (
        build.stamp(html, "abc")
        == '<link href="style.css?v=abc"><script src="app.js?v=abc"></script>'
    )


def test_served_page_carries_the_version_of_its_files():
    html = (build.PAGE / "index.html").read_text()

    assert build.stamp(html, build.version()) == html


@pytest.mark.parametrize(("role", "name"), [("tune", "final_t4"), ("test", "final")])
def test_finds_of_a_run_are_those_of_its_three_models(role, name):
    sources = build.sources("final", role)

    assert [path.name for path in sources] == [
        f"finds_{name}_s{seed}_{role}.csv" for seed in range(3)
    ]
