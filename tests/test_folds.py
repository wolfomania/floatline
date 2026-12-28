import pandas as pd
import pytest

from tanks import folds


def scene(name, port, satellite="ICEYE", role="train"):
    return {"scene": name, "port": port, "satellite": satellite, "role": role}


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
PLACES = pd.DataFrame({"scene": ["a1", "b1", "c1", "d1"], "area_km2": [25.0, 25.0, 250.0, 250.0]})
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


def test_every_port_is_held_out_once():
    held = [folds.fold(SCENES, VISIBLE, PLACES, index)[1] for index in (0, 1)]
    assert sorted(held[0] + held[1]) == ["A", "B", "C", "D"]


def test_a_fold_can_leave_out_a_satellite():
    chosen, _ = folds.fold(SCENES, VISIBLE, PLACES, 0, satellites=["ICEYE"])
    assert not {"a2", "u1"} & set(chosen["train"])


def test_an_image_without_an_area_is_an_error():
    with pytest.raises(ValueError, match="d1"):
        folds.table(SCENES, VISIBLE, PLACES[PLACES["scene"] != "d1"])


def test_a_fold_index_other_than_0_or_1_is_an_error():
    with pytest.raises(ValueError):
        folds.fold(SCENES, VISIBLE, PLACES, 2)
