import pytest

from tanks import ports


def test_distance_between_rotterdam_and_antwerp():
    assert ports.distance_km(4.15, 51.95, 4.35, 51.26) == pytest.approx(78, abs=1)
