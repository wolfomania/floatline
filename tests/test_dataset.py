import json

import numpy as np
import pandas as pd
import pytest

from tanks import dataset, rings, score
from tanks.frame import Frame

VIEW = Frame(lon=4.15, lat=51.95, bearing=20, layover=1.4, size=1200, pixel=0.5)


def tanks(*rows):
    table = pd.DataFrame(rows, columns=["row", "col", "diameter", "height", "is_water"])
    table["mapped"] = True
    lon, lat = VIEW.to_world(table["row"], table["col"])
    return table.assign(osm_id=[f"w{index}" for index in table.index], lon=lon, lat=lat)


def test_boxes_cover_base_and_rim():
    boxes = dataset.boxes(VIEW, tanks((600, 600, 40, 10, False)))
    np.testing.assert_allclose(boxes, [[560, 532, 640, 640]], atol=0.01)


@pytest.mark.parametrize("down, left", [(12, 6), (-120, 40)])
def test_a_shifted_picture_is_located(down, left):
    rng = np.random.default_rng(2)
    places = [(320, 330), (340, 800), (800, 350), (870, 820), (560, 590), (500, 900)]
    elsewhere = [(9000 + 200 * index, 9000, 90, 20, False) for index in range(100)]
    table = tanks(*[(row, col, 30, 12, False) for row, col in places], *elsewhere)
    rows, cols = np.indices((1200, 1200))
    image = rng.normal(90, 10, rows.shape)
    for row, col in places:
        gap = np.hypot(rows - (row + down), cols - (col - left))
        image[(np.abs(gap - 30) < 1.5) & (rows < row + down)] = 230
    shift = dataset.locate(image.clip(1, 255).astype("uint8"), VIEW, table)
    assert shift[:2] == pytest.approx((-down / 2, -left / 2), abs=1)


def test_too_few_tanks_leave_the_place_unchanged():
    shift = dataset.locate(
        np.full((1200, 1200), 90, "uint8"), VIEW, tanks((600, 600, 40, 10, False))
    )
    assert shift == (0, 0, 0)
    assert not dataset.aligned(shift)


SPOTS = [(330, 320), (340, 520), (600, 330), (850, 350), (620, 580), (860, 560)]


def picture(places=(), radius=30, ring=230, hollow=True, seed=2, image=None):
    rows, cols = np.indices((1200, 1200))
    if image is None:
        image = np.random.default_rng(seed).normal(90, 10, rows.shape)
    for row, col in places:
        gap = np.hypot(rows - row, cols - col)
        if hollow:
            image[(gap < 0.8 * radius) & (rows >= row)] = 40
        image[(np.abs(gap - radius) < 1.5) & (rows < row)] = ring
    return image.clip(0, 255)


def moved(places, down, left):
    return [(row + down, col - left) for row, col in places]


def locate(image, table):
    return dataset.locate(image.astype("uint8"), VIEW, table)


def outlines(places, diameter):
    return tanks(*[(row, col, diameter, 12, False) for row, col in places])


@pytest.mark.parametrize("down, left", [(-90, 24), (50, -30)])
def test_a_distant_shift_is_located(down, left):
    shift = locate(picture(moved(SPOTS, down, left)), outlines(SPOTS, 30))
    assert shift[:2] == pytest.approx((-down / 2, -left / 2), abs=1)


def test_the_dark_inside_decides_between_two_rows_of_rings():
    image = picture(moved(SPOTS, 40, 0), hollow=False, ring=180)
    image = picture(moved(SPOTS, -10, 10), ring=150, image=image)
    shift = locate(image, outlines(SPOTS, 30))
    assert shift[:2] == pytest.approx((5, -5), abs=1)


def test_large_tanks_without_picture_do_not_use_up_the_guides():
    image = picture(moved(SPOTS, 12, 6))
    image[:, 700:] = 0
    blind = [(300 + 7 * index, 760 + index % 2) for index in range(90)]
    table = tanks(
        *[(row, col, 30, 12, False) for row, col in SPOTS],
        *[(row, col, 60, 12, False) for row, col in blind],
    )
    assert locate(image, table)[:2] == pytest.approx((-6, -3), abs=1)


def test_small_tanks_are_guides_too():
    shift = locate(picture(moved(SPOTS, 12, 6), radius=12), outlines(SPOTS, 12))
    assert shift[:2] == pytest.approx((-6, -3), abs=1)


def test_tanks_near_the_edge_are_guides_too():
    spots = [(100, 150), (110, 1050), (600, 80), (1100, 160), (1090, 1000), (600, 1120)]
    shift = locate(picture(moved(spots, 12, 6)), outlines(spots, 30))
    assert shift[:2] == pytest.approx((-6, -3), abs=1)


def test_clear_rings_count_as_aligned():
    assert dataset.aligned(locate(picture(moved(SPOTS, 12, 6)), outlines(SPOTS, 30)))


@pytest.mark.parametrize("seed", [1, 3, 5])
def test_noise_does_not_count_as_aligned(seed):
    assert not dataset.aligned(locate(picture(seed=seed), outlines(SPOTS, 30)))


def test_only_tanks_inside_the_picture_are_visible():
    image = np.full((1200, 1200), 90, "uint8")
    image[:, :500] = 0
    table = tanks((600, 700, 40, 10, False), (600, 300, 40, 10, False), (300, 900, 15, 10, False))
    seen = dataset.visible(image, VIEW, table, rings.Placement(5, -2, 1))
    assert seen[["row", "col"]].to_numpy() == pytest.approx(
        np.array([[590, 696], [290, 896]]), abs=1
    )
    assert seen["counts"].tolist() == [True, False]


def test_a_tank_missing_from_the_map_is_seen_but_does_not_count():
    image = np.full((1200, 1200), 90, "uint8")
    table = tanks((600, 700, 40, 10, False)).assign(mapped=False)
    seen = dataset.visible(image, VIEW, table, rings.Placement(0, 0, 1))
    assert seen["counts"].tolist() == [False]


def test_a_found_box_becomes_the_same_outline_again():
    table = tanks((600, 700, 40, 12, False), (300, 900, 25, 18, False))
    shift = rings.Placement(5, -2, 1)
    drawn = dataset.move(dataset.boxes(VIEW, table), shift, VIEW.pixel)
    again = dataset.outline(VIEW, shift, drawn)
    assert again[["diameter", "height"]].to_numpy() == pytest.approx(
        table[["diameter", "height"]].to_numpy(), abs=0.01
    )
    assert again[["lon", "lat"]].to_numpy() == pytest.approx(
        table[["lon", "lat"]].to_numpy(), abs=1e-6
    )


def test_boxes_move_with_the_picture():
    moved = dataset.move(np.array([[10, 10, 20, 20]], float), rings.Placement(5, -2, 1), pixel=0.5)
    assert moved.tolist() == [[6, 0, 16, 10]]


def test_base_is_recovered_from_the_box():
    row, col, radius = dataset.base(np.array([[560, 532, 640, 640]], float))
    assert (row[0], col[0], radius[0]) == pytest.approx((600, 600, 40))


def test_tiles_with_tanks_are_kept_and_empty_ones_are_sampled():
    image = np.full((1200, 1200), 90, "uint8")
    cut = dataset.cut(image, np.array([[560, 532, 640, 640]], float), empty_share=0.5, seed=1)
    with_tanks = [tile for tile in cut if len(tile.boxes)]
    assert with_tanks
    assert len(cut) - len(with_tanks) == round(0.5 * len(with_tanks))


def test_every_tile_is_kept_when_searching():
    cut = dataset.cut(np.full((1200, 1200), 90, "uint8"), np.empty((0, 4)), 0, 0, everything=True)
    assert len(cut) == 9


def test_tiles_without_picture_are_skipped():
    assert dataset.cut(np.zeros((1200, 1200), "uint8"), np.empty((0, 4)), 1.0, seed=1) == []


def test_coco_file_lists_every_box(tmp_path):
    tile = dataset.Tile(0, 0, np.zeros((576, 576), "uint8"), np.array([[10, 20, 50, 80.0]]))
    dataset.save([("scene", tile)], tmp_path)
    content = json.loads((tmp_path / "_annotations.coco.json").read_text())
    assert content["annotations"][0]["bbox"] == [10, 20, 40, 60]
    assert (tmp_path / content["images"][0]["file_name"]).exists()


def test_two_finds_cannot_stand_on_the_same_ground():
    found = np.array([[0, 0, 40, 60], [10, 30, 30, 55], [42, 0, 82, 60]], float)
    keep = dataset.stand_apart(found, np.array([0.9, 0.8, 0.7]))
    assert keep.tolist() == [0, 2]


def test_finds_are_read_with_their_base_circle(tmp_path):
    path = tmp_path / "finds.csv"
    path.write_text("scene,left,top,right,bottom,score\na,10,0,30,50,0.9\n")
    find = dataset.read_finds(path).iloc[0]
    assert (find["row"], find["col"], find["radius"]) == (40, 20, 10)


def test_only_images_with_a_place_are_usable():
    scenes = [{"scene": "a"}, {"scene": "b"}]
    assert dataset.usable(scenes, [{"scene": "b"}]) == [{"scene": "b"}]


def test_label_errors_belong_to_one_image():
    errors = [{"scene": "a", "osm_id": "w1"}, {"scene": "b", "osm_id": "w2"}]
    assert dataset.rejected(errors, "a") == {"w1"}
    rows = [{"scene": scene, "osm_id": "w1", "counts": True} for scene in ("a", "b")]
    assert [row["counts"] for row in dataset.strike(rows, errors)] == [False, True]
    assert rows[0]["counts"]


def test_a_box_on_a_rejected_place_is_neither_found_nor_wrong():
    rows = [
        {"scene": "a", "osm_id": "w1", "row": 100, "col": 100, "radius": 20, "counts": True},
        {"scene": "a", "osm_id": "w2", "row": 300, "col": 300, "radius": 20, "counts": True},
    ]
    struck = pd.DataFrame(dataset.strike(rows, [{"scene": "a", "osm_id": "w1"}]))
    finds = pd.DataFrame({"row": [100, 300], "col": [100, 300], "score": [0.9, 0.8]})
    hits, wrong = score.match(struck, finds)
    assert hits.tolist() == [0.8]
    assert wrong.tolist() == []


def test_the_rejected_tanks_can_be_counted_again():
    visible = pd.DataFrame(
        {
            "scene": ["a", "a", "a", "a", "b"],
            "osm_id": ["w1", "small", "basin", "new", "w1"],
            "counts": [False, False, False, False, False],
        }
    )
    mapped = pd.DataFrame(
        {
            "osm_id": ["w1", "small", "basin"],
            "diameter": [30.0, 15.0, 45.0],
            "is_water": [False, False, True],
        }
    )
    errors = pd.DataFrame({"scene": ["a"] * 4, "osm_id": ["w1", "small", "basin", "new"]})
    again = dataset.with_rejected(visible, mapped, errors)
    assert again["counts"].tolist() == [True, False, False, False, False]
    assert not visible["counts"].any()


def test_no_label_error_counts():
    errors = pd.read_csv("data/label_errors.csv")
    seen = pd.read_csv("data/visible.csv")
    both = errors.merge(seen, on=["scene", "osm_id"], how="left")
    assert len(errors) == 150
    assert errors.equals(errors.sort_values(["scene", "osm_id"], ignore_index=True))
    assert both["counts"].eq(False).all()


def test_no_left_out_image_is_in_the_tables():
    left = pd.read_csv("data/left_out.csv")
    assert len(left) == 5
    for name in ("places", "visible"):
        assert not pd.read_csv(f"data/{name}.csv")["scene"].isin(left["scene"]).any()


def test_standing_apart_by_cells_keeps_what_comparing_every_pair_keeps():
    rng = np.random.default_rng(1)
    corner = rng.uniform(0, 400, (2000, 2))
    width = rng.uniform(4, 80, 2000)
    found = np.column_stack([corner, corner + np.column_stack([width, width])])
    scores = rng.integers(1, 100, len(found)) / 100
    row, col, radius = dataset.base(found)
    kept = []
    for index in np.argsort(-scores, kind="stable"):
        gap = np.hypot(row[kept] - row[index], col[kept] - col[index])
        if (gap >= dataset.CLOSEST * (radius[kept] + radius[index])).all():
            kept.append(index)
    assert dataset.stand_apart(found, scores).tolist() == kept


def test_boxes_mostly_without_picture_are_dropped():
    image = np.full((576, 576), 90, "uint8")
    image[:, 300:] = 0
    labels = np.array([[10, 10, 30, 30], [290, 10, 330, 30], [280, 40, 310, 60]], float)
    (tile,) = dataset.cut(image, labels, 0, 0, share=0.5)
    assert tile.boxes.tolist() == [[10, 10, 30, 30], [280, 40, 310, 60]]
