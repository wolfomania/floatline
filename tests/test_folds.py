import pandas as pd
import pytest

from tanks import folds


def scene(name, port, satellite="ICEYE", role="train", east_km=None):
    lon = ord(port) * 1.0 if east_km is None else east_km / 111.2
    box = {"west": lon, "east": lon, "south": 0.0, "north": 0.0}
    return {"scene": name, "port": port, "satellite": satellite, "role": role, **box}


SCENES = [
    scene("a1", "A"),
    scene("b1", "B"),
    scene("c1", "C"),
    scene("d1", "D"),
    scene("t1", "T", role="tune"),
    scene("x1", "X", role="test"),
    scene("r1", "R", role="check"),
]
PLACES = [{"scene": name} for name in ("a1", "b1", "c1", "d1", "t1", "u1", "n1")]
GROUPS = pd.DataFrame({"port": ["A", "B", "C", "D", "T"], "group": ["A", "B", "B", "C", "C"]})


def test_a_group_is_held_out_and_the_validation_port_trains():
    training, searched = folds.split(SCENES, PLACES, GROUPS, "A")
    assert training == ["b1", "c1", "d1", "t1"]
    assert searched == ["a1"]


def test_the_validation_port_can_be_held_out():
    training, searched = folds.split(SCENES, PLACES, GROUPS, "C")
    assert searched == ["d1", "t1"]
    assert not {"d1", "t1"} & set(training)


def test_no_port_is_held_out_of_all():
    training, searched = folds.split(SCENES, PLACES, GROUPS, "all")
    assert training == ["a1", "b1", "c1", "d1", "t1"]
    assert searched == []


def test_of_umbra_only_three_ports_train():
    scenes = [*SCENES, scene("u1", "Antwerp"[0], "Umbra"), scene("h1", "H", "Umbra")]
    scenes[-2]["port"] = "Antwerp"
    training, _ = folds.split(scenes, PLACES, GROUPS, "all")
    assert "u1" in training and "h1" not in training


def test_an_image_close_to_a_held_out_port_under_another_name_does_not_train():
    near = scene("n1", "N", east_km=ord("A") * 111.2 + 10)
    near["satellite"], near["port"] = "Umbra", "Hamburg"
    assert "n1" not in folds.split([*SCENES, near], PLACES, GROUPS, "A")[0]
    assert "n1" in folds.split([*SCENES, near], PLACES, GROUPS, "B")[0]


def test_an_image_that_was_not_aligned_is_left_out():
    training, _ = folds.split(SCENES, PLACES[:3], GROUPS, "all")
    assert training == ["a1", "b1", "c1"]


def test_an_unknown_group_is_an_error():
    with pytest.raises(ValueError):
        folds.split(SCENES, PLACES, GROUPS, "Z")


def test_every_group_of_the_written_split_holds_its_images_out():
    searched = [folds.images(group)[1] for group in "ABCDE"]
    together = [name for part in searched for name in part]
    assert len(together) == len(set(together))
    for group, part in zip("ABCDE", searched, strict=True):
        assert not set(part) & set(folds.images(group)[0])
