import pandas as pd
import pytest

from tanks import ports


def scenes(*rows):
    return pd.DataFrame(rows, columns=["scene", "port", "role", "lon", "lat"])


def test_distance_between_rotterdam_and_antwerp():
    assert ports.distance_km(4.15, 51.95, 4.35, 51.26) == pytest.approx(78, abs=1)


def test_split_accepts_ports_that_are_far_apart():
    table = scenes(("a", "Lisbon", "test", -9.2, 38.7), ("b", "Hamburg", "train", 9.9, 53.5))
    ports.check_split(table)


def test_split_rejects_a_training_port_next_to_a_test_port():
    table = scenes(("a", "Copenhagen", "test", 12.6, 55.7), ("b", "Malmo", "train", 13.0, 55.6))
    with pytest.raises(ValueError, match="Copenhagen"):
        ports.check_split(table)


def test_split_rejects_one_port_with_two_roles():
    table = scenes(("a", "Tianjin", "tune", 117.7, 39.0), ("b", "Tianjin", "train", 117.7, 39.0))
    with pytest.raises(ValueError, match="Tianjin"):
        ports.check_split(table)


def test_same_role_may_be_close():
    ports.check_split(scenes(("a", "A", "train", 51.5, 25.9), ("b", "B", "train", 51.6, 25.9)))
