import pandas as pd
import pytest

from tanks import folds


def scene(name, port, satellite="ICEYE", role="train", east_km=None):
    lon = ord(port) * 1.0 if east_km is None else east_km / 111.2
    box = {"west": lon, "east": lon, "south": 0.0, "north": 0.0}
    return {"scene": name, "port": port, "satellite": satellite, "role": role, **box}


SCENES = [
    scene("a1", "A"),
    scene("a2", "A", "Umbra"),
    scene("b1", "B"),
    scene("c1", "C"),
    scene("d1", "D"),
    scene("u1", "U", "Umbra"),
    scene("t1", "T", role="tune"),
    scene("x1", "X", role="test"),
    scene("r1", "R", role="check"),
]
PLACES = pd.DataFrame(
    {
        "scene": ["a1", "b1", "c1", "d1", "a2", "u1", "t1"],
        "area_km2": [25.0, 25.0, 250.0, 250.0, 25.0, 25.0, 25.0],
    }
)
VISIBLE = pd.DataFrame(
    {
        "scene": ["a1"] * 10 + ["b1"] * 10 + ["c1"] * 2 + ["d1"] * 2 + ["a2"] * 50,
        "counts": [True] * 74,
    }
)


def test_the_halves_balance_tanks_ports_and_area():
    table = folds.table(SCENES, VISIBLE, PLACES).set_index("port")
    totals = table.groupby("fold")[["tanks", "area_km2"]].sum()
    assert totals["tanks"].tolist() == [12, 12]
    assert totals["area_km2"].tolist() == [275.0, 275.0]
    assert table["fold"].value_counts().tolist() == [2, 2]


def test_the_table_covers_only_training_ports_with_iceye_images():
    table = folds.table(SCENES, VISIBLE, PLACES)
    assert table["port"].tolist() == ["A", "B", "C", "D"]
    assert table["images"].tolist() == [1, 1, 1, 1]


def test_the_split_does_not_depend_on_the_order_of_the_rows():
    again = folds.table(SCENES[::-1], VISIBLE.iloc[::-1], PLACES.iloc[::-1])
    pd.testing.assert_frame_equal(again, folds.table(SCENES, VISIBLE, PLACES))


@pytest.mark.parametrize("index", [0, 1])
def test_a_fold_keeps_each_port_together(index):
    chosen, held = folds.fold(SCENES, VISIBLE, PLACES, index)
    hidden = {row["scene"] for row in SCENES if row["port"] in held}
    assert set(chosen) == {"train", "valid"}
    assert chosen["valid"] == ["t1"]
    assert "u1" in chosen["train"]
    assert set(chosen["train"]) == {"a1", "a2", "b1", "c1", "d1", "u1"} - hidden


def test_a_fold_drops_an_image_close_to_a_held_out_port_under_another_name():
    near = scene("n1", "N", "Umbra", east_km=ord("A") * 111.2 + 10)
    places = pd.concat([PLACES, pd.DataFrame({"scene": ["n1"], "area_km2": [25.0]})])
    frozen = pd.DataFrame({"port": ["A", "B", "C", "D"], "fold": [0, 1, 1, 1]})
    held_out, _ = folds.fold([*SCENES, near], VISIBLE, places, 0, frozen=frozen)
    other, _ = folds.fold([*SCENES, near], VISIBLE, places, 1, frozen=frozen)
    assert "n1" not in held_out["train"] and "n1" in other["train"]


def test_every_port_is_held_out_once():
    held = [folds.fold(SCENES, VISIBLE, PLACES, index)[1] for index in (0, 1)]
    assert sorted(held[0] + held[1]) == ["A", "B", "C", "D"]


def test_a_fold_can_leave_out_a_satellite():
    chosen, _ = folds.fold(SCENES, VISIBLE, PLACES, 0, satellites=["ICEYE"])
    assert not {"a2", "u1"} & set(chosen["train"])


def test_an_image_that_was_not_aligned_is_left_out():
    places = PLACES[PLACES["scene"] != "d1"]
    assert folds.table(SCENES, VISIBLE, places)["port"].tolist() == ["A", "B", "C"]
    chosen, held = folds.fold(SCENES, VISIBLE, places, 0)
    assert "d1" not in chosen["train"] and "D" not in held


def test_the_written_split_holds_port_fold_and_tanks(tmp_path):
    path = tmp_path / "folds.csv"
    folds.freeze(SCENES, VISIBLE, PLACES, path)
    written = pd.read_csv(path)
    assert written.columns.tolist() == ["port", "fold", "tanks"]
    pd.testing.assert_frame_equal(written, folds.table(SCENES, VISIBLE, PLACES)[written.columns])


def test_a_written_split_wins_over_a_new_one():
    frozen = pd.DataFrame({"port": ["A", "B", "C", "D"], "fold": [0, 0, 0, 1]})
    chosen, held = folds.fold(SCENES, VISIBLE, PLACES, 1, frozen=frozen)
    assert held == ["D"]
    assert "d1" not in chosen["train"] and "c1" in chosen["train"]


def test_a_port_missing_from_the_written_split_is_an_error():
    frozen = pd.DataFrame({"port": ["A", "B", "C"], "fold": [0, 0, 1]})
    with pytest.raises(ValueError, match="D"):
        folds.fold(SCENES, VISIBLE, PLACES, 0, frozen=frozen)


def test_a_fold_index_other_than_0_or_1_is_an_error():
    with pytest.raises(ValueError):
        folds.fold(SCENES, VISIBLE, PLACES, 2)


def test_the_written_split_matches_the_labels():
    scenes = pd.read_csv("data/scenes.csv").to_dict("records")
    visible, places = pd.read_csv("data/visible.csv"), pd.read_csv("data/places.csv")
    now = folds.table(scenes, visible, places)[["port", "fold", "tanks"]]
    written = pd.read_csv("data/folds.csv").dropna(subset=["fold"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(written[now.columns].astype({"fold": int}), now)


GROUPS = pd.DataFrame({"port": ["A", "B", "C", "D", "T"], "group": ["A", "B", "B", "C", "C"]})


def test_a_group_is_held_out_and_the_validation_port_trains():
    chosen, held = folds.fold(SCENES, VISIBLE, PLACES, "A", frozen=GROUPS)
    assert held == ["A"]
    assert chosen["valid"] == []
    assert set(chosen["train"]) == {"b1", "c1", "d1", "u1", "t1"}


def test_the_validation_port_can_be_held_out():
    chosen, held = folds.fold(SCENES, VISIBLE, PLACES, "C", frozen=GROUPS)
    assert held == ["D", "T"]
    assert not {"d1", "t1"} & set(chosen["train"])


def test_no_port_is_held_out_of_all():
    chosen, held = folds.fold(SCENES, VISIBLE, PLACES, "all", frozen=GROUPS)
    assert held == []
    assert set(chosen["train"]) == {"a1", "a2", "b1", "c1", "d1", "u1", "t1"}


def test_an_unknown_group_is_an_error():
    with pytest.raises(ValueError):
        folds.fold(SCENES, VISIBLE, PLACES, "Z", frozen=GROUPS)


def test_a_written_split_with_groups_is_not_overwritten(tmp_path):
    path = tmp_path / "folds.csv"
    GROUPS.to_csv(path, index=False)
    with pytest.raises(ValueError):
        folds.freeze(SCENES, VISIBLE, PLACES, path)
