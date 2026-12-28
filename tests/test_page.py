import numpy as np
import pytest

from page import build

INSET = 1.5


def tank(radius, wall, before, after):
    return {"radius": radius, "wall": wall, "2024": {"roof": before}, "2026": {"roof": after}}


def litres(radius, height):
    return np.pi * (radius - INSET) ** 2 * height * 1000


def test_totals_count_litres_and_share_of_the_tanks_that_show_a_roof():
    tanks = {"a": tank(11.5, 20, 10, 5), "b": tank(21.5, 20, None, 10)}

    totals = build.totals(tanks)

    assert totals["count"] == 2
    assert totals["stored"] == pytest.approx(litres(11.5, 5) + litres(21.5, 10))
    assert totals["room"] == pytest.approx(litres(11.5, 20) + litres(21.5, 20))
    assert totals["share"] == pytest.approx(totals["stored"] / totals["room"])


def test_totals_compare_only_the_tanks_read_in_both_images():
    tanks = {"a": tank(11.5, 20, 10, 5), "b": tank(21.5, 20, None, 10)}

    totals = build.totals(tanks)

    assert totals["common"] == 1
    assert totals["before"] == pytest.approx(litres(11.5, 10))
    assert totals["after"] == pytest.approx(litres(11.5, 5))


def test_fixed_roofs_leave_every_total_and_are_counted_once():
    tanks = {"a": tank(11.5, 20, 10, 5), "b": tank(21.5, 20, None, 10)}

    kept, excluded = build.without_fixed(tanks, {"b", "unread"})

    assert excluded == 1
    assert kept["b"]["2026"]["roof"] is None
    assert build.totals(kept)["count"] == 1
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
