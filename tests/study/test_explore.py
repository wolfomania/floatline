import numpy as np
import pandas as pd
from PIL import Image

from study import explore


def test_load_keeps_only_images_that_may_be_looked_at():
    scenes = pd.DataFrame({"scene": ["a", "b"], "role": ["train", "test"]})

    kept = explore.allowed(scenes)

    assert list(explore.of_scenes(pd.DataFrame({"scene": ["a", "b"]}), kept)["scene"]) == ["a"]


def test_incidence_is_45_degrees_when_shift_equals_height():
    assert explore.incidence(1.0) == 45


def test_gap_is_measured_between_walls():
    edge, ratio = explore.gaps(np.array([0.0, 0.0]), np.array([0.0, 30.0]), np.array([10.0, 5.0]))

    assert edge.tolist() == [15, 15]
    assert ratio.tolist() == [2, 2]


def test_lone_tank_has_no_neighbour():
    edge, _ = explore.gaps(np.array([0.0]), np.array([0.0]), np.array([10.0]))

    assert np.isinf(edge[0])


def test_box_of_farther_tank_hides_the_footprint_behind_it():
    rows, cols, radii = np.array([50.0, 80.0]), np.array([50.0, 50.0]), np.array([10.0, 10.0])
    tanks = pd.DataFrame({"row": rows, "col": cols, "radius": radii, "lift": [0.0, 40.0]})

    hidden = explore.hidden_shares(explore.full_boxes(tanks), rows, cols, radii)

    assert hidden.tolist() == [1, 0]


def test_tile_members_marks_a_box_cut_by_the_edge():
    boxes = np.array([[10.0, 10.0, 30.0, 30.0], [560.0, 10.0, 580.0, 30.0]])

    members = explore.tile_members(boxes, np.array([(0, 0)]))

    assert members == [(0, 0, False), (1, 0, True)]


def test_brightness_leaves_out_pixels_without_data():
    pixels = np.zeros((1, 32, 32), "uint8")
    pixels[:, :16] = 255

    result = explore.brightness(pixels)

    assert result["median"] == 255
    assert result["floor"] == 0


def test_contrast_is_tank_minus_surrounding_ground():
    pixels = np.full((100, 100), 50, "uint8")
    pixels[40:61, 40:61] = 90

    looks = explore.tank_looks(pixels, np.array([40.0, 40.0, 60.0, 60.0]), 10)

    assert looks["contrast"] == 40


def test_outcomes_marks_found_and_wrong():
    places = pd.DataFrame({"scene": ["a"], "area_km2": [100.0]})
    visible = pd.DataFrame(
        {"scene": "a", "osm_id": ["w1", "w2"], "row": [20.0, 200.0], "col": [20.0, 200.0]}
    ).assign(radius=10.0, counts=True)
    finds = pd.DataFrame(
        {"scene": "a", "left": [10, 400], "top": [10, 400], "right": [30, 420]}
    ).assign(bottom=[30, 420], score=[0.9, 0.5])

    tanks, wrong, limits = explore.outcomes(places, visible, finds, budgets=(0,))

    assert tanks["found_0"].tolist() == [True, False]
    assert wrong["score"].tolist() == [0.5]
    assert limits[0] == 0.5


def test_mosaic_joins_overlapping_tiles(tmp_path):
    pixels = np.stack([np.full((576, 576), value, "uint8") for value in (1, 2)])
    np.savez(tmp_path / "a.npz", pixels=pixels, corners=[(0, 0), (0, 384)], owner=[], boxes=[])

    picture = explore.mosaic(tmp_path, "a", 10, 576, 40)

    assert picture[20].tolist() == [1] * 0 + [2] * 40
    assert not picture[0].any()


def test_views_count_the_tiles_that_show_a_tank(tmp_path):
    np.savez(tmp_path / "a.npz", pixels=[], corners=[(0, 0), (0, 0)], owner=[], boxes=[])
    tanks = pd.DataFrame(
        {"scene": ["a"], "role": "train", "satellite": "ICEYE", "osm_id": "w1", "row": 100.0}
    ).assign(col=100.0, radius=10.0, lift=5.0, diameter=10.0, rejected=False)

    assert explore.views_per_tank(tmp_path, tanks)["views"].tolist() == [2]


def test_picture_is_saved_within_its_byte_limit(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (400, 400), "uint8")

    explore.save_under(Image.fromarray(noise).convert("RGB"), tmp_path / "a.webp", 20_000)

    assert (tmp_path / "a.webp").stat().st_size <= 20_000


def test_outlying_marks_only_the_far_value():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 40.0])

    assert explore.outlying(values).tolist() == [False, False, False, False, True]


def test_overlapping_pairs_need_close_centres():
    tanks = pd.DataFrame(
        {"scene": "a", "osm_id": ["w1", "w2", "w3"], "row": 0.0, "col": [0.0, 5.0, 100.0]}
    ).assign(radius=10.0, role="train", rejected=False, diameter=10.0, port="p", satellite="ICEYE")

    assert explore.overlapping_pairs(tanks)["pair"].tolist() == ["w1 w2"]


def test_flatten_changes_only_the_bright_levels():
    levels = np.array([[0, 1], [80, 180]], "uint8")
    assert explore.flatten(levels, 0.6).tolist() == [[0, 1], [80, 140]]
