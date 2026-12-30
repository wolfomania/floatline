import json

import numpy as np
import pandas as pd
import pytest

from page import build
from study import scoring
from tanks import score
from tanks.frame import Frame


def tank(radius, wall, before, after):
    return {"radius": radius, "wall": wall, "2024": {"roof": before}, "2026": {"roof": after}}


def litres(radius, height):
    return np.pi * radius**2 * height * 1000


def test_numbers_give_the_count_and_one_tank_on_both_dates():
    tanks = {"a": tank(10, 20, 10, 5), "b": tank(20, 20, None, 10), "c": tank(20, 20, 3, None)}

    numbers = build.numbers(tanks, "a")

    assert (numbers["count"], numbers["open"], numbers["wall"]) == (2, 3, 20)
    assert numbers["2024"] == {"roof": 10, "share": 0.5, "litres": pytest.approx(litres(10, 10))}
    assert numbers["2026"] == {"roof": 5, "share": 0.25, "litres": pytest.approx(litres(10, 5))}


def test_the_page_data_holds_no_total_of_the_port():
    story = json.loads((build.ASSETS / "story.json").read_text())

    assert "totals" not in story
    assert not {"stored", "room", "before", "after"} & set(story["numbers"])


def test_the_page_shows_the_saved_levels_of_the_open_tanks():
    levels = pd.read_csv(build.RESULTS / "levels_from_list.csv")
    shown = levels[(levels["scene"] == build.YEARS["2026"]) & (levels["top"] == "open")]
    shown = shown.dropna(subset="foot_up").set_index("osm_id")
    story = json.loads((build.ASSETS / "story.json").read_text())
    drawn = {name: tank["2026"] for name, tank in story["tanks"].items() if "2026" in tank}

    assert set(drawn) == set(shown.index)
    assert story["numbers"]["open"] == len(shown)
    assert story["numbers"]["count"] == (shown["status"] == "level").sum()
    assert drawn[build.EXAMPLE]["roof"] == pytest.approx(shown.loc[build.EXAMPLE, "level"])


def test_the_level_data_of_the_page_is_that_of_the_repository():
    frames = pd.read_csv(build.DATA / "frames.csv", index_col="scene")
    story = json.loads((build.ASSETS / "story.json").read_text())

    fresh = json.loads(json.dumps(build.level_data(frames)))

    assert {key: story[key] for key in fresh} == fresh


def test_the_picture_of_the_readme_shows_the_roof_ring_in_orange():
    levels = pd.read_csv(build.RESULTS / "levels_from_list.csv")

    picture = np.asarray(build.still(levels)).astype(int)

    assert picture.shape == (675, 1200, 3)
    orange = np.argwhere(picture[..., 0] - picture[..., 2] > 150)
    assert np.ptp(orange[:, 1]) == pytest.approx(2 * 39 / 0.25 * 1200 / 1066, abs=8)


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


def test_view_counts_tanks_found_and_circles_on_nothing():
    tanks = pd.DataFrame(
        {
            "row": [10.0, 50.0, 90.0, 200.0],
            "col": [10.0, 50.0, 90.0, 200.0],
            "radius": 5.0,
            "counts": True,
        }
    )
    found = pd.DataFrame(
        {"row": [10.0, 130.0, 160.0], "col": [10.0, 130.0, 160.0], "radius": 5.0, "score": 0.9}
    )
    real = pd.DataFrame({"row": [130.0], "col": [130.0]})

    result = build.view_result(tanks, found, real, lambda rows, cols: rows < 180)

    assert result == {"tanks": 3, "found": 1, "wrong": 1}


@pytest.mark.skipif(
    not all(path.exists() for role in ("tune", "test") for path in build.sources(build.RUN, role)),
    reason="the finds are not in cache/",
)
def test_numbers_of_the_unseen_port_are_those_of_the_test_data():
    last = json.loads((build.ASSETS / "last.json").read_text())
    places = pd.read_csv(build.DATA / "places.csv")
    visible = pd.read_csv(build.DATA / "visible.csv")
    exam = json.loads((build.PAGE.parent / "experiments" / "exam" / "result.json").read_text())

    tanks = scoring.matched(
        places[places["role"] == "test"],
        visible,
        build.finds(build.RUN, "test"),
        build.limit(build.RUN),
    )

    assert (last["test"]["images"], last["test"]["tanks"]) == (exam["images"]["used"], len(tanks))
    assert last["test"]["found"] == int(tanks["seen"].sum())
    assert last["test"]["cut"] == round(build.limit(build.RUN), 3)
    assert last["test"]["budget"] == build.WRONG_PER_100_KM2
    places = places[places["role"] == "test"]
    finds = build.finds(build.RUN, "test")
    above = finds[finds["score"] > build.limit(build.RUN)]
    wrong = sum(
        len(score.match(visible[visible["scene"] == name], above[above["scene"] == name])[1])
        for name in places["scene"]
    )
    assert last["test"]["wrong_per_100_km2"] == round(100 * wrong / places["area_km2"].sum(), 1)
    name = last["scene"]
    frame = pd.read_csv(build.DATA / "frames.csv", index_col="scene").loc[name]
    view = Frame(**frame[["lon", "lat", "bearing", "layover", "size", "pixel"]])
    found = build.sure(build.RUN, "test", name).reset_index(drop=True)
    lon, lat = view.to_world(found["row"].median(), found["col"].median())
    around = Frame(float(lon), float(lat), 0, 0, build.LAST_SIZE, build.LAST_PIXEL)
    listed = visible[visible["scene"] == name].reset_index(drop=True)
    y, x = around.to_pixel(*view.to_world(listed["row"].to_numpy(), listed["col"].to_numpy()))
    shown = (
        listed["counts"].to_numpy(bool)
        & (x > 0)
        & (x < build.LAST_SIZE)
        & (y > 0)
        & (y < build.LAST_SIZE)
    )
    taken = scoring.pairs(listed, found)
    y, x = around.to_pixel(*view.to_world(found["row"].to_numpy(), found["col"].to_numpy()))
    circles = (x > 0) & (x < build.LAST_SIZE) & (y > 0) & (y < build.LAST_SIZE)
    assert len(last["found"]) == int(circles.sum())
    assert last["view"]["tanks"] == int(shown.sum())
    assert last["view"]["found"] == int((shown & (taken >= 0)).sum())
    assert last["view"]["wrong"] <= len(last["found"]) - last["view"]["found"]
