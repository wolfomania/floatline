import pandas as pd

from tanks import checks


def levels(*rows):
    return pd.DataFrame(rows, columns=["osm_id", "scene", "roof", "shows_roof"])


def test_only_clear_roofs_minutes_apart_are_paired():
    table = levels(
        ("a", "UMBRA_X_2025-10-15-21-29-25", 5.0, True),
        ("a", "UMBRA_X_2025-10-15-21-29-42", 5.4, True),
        ("a", "UMBRA_X_2025-10-17-21-29-42", 9.0, True),
        ("b", "UMBRA_X_2025-10-15-21-29-25", 3.0, True),
        ("b", "UMBRA_X_2025-10-15-21-29-42", 8.0, False),
    )
    pairs = checks.minutes_apart(table)
    assert pairs[["osm_id", "roof", "roof_later"]].to_numpy().tolist() == [["a", 5.0, 5.4]]
    assert checks.within(pairs["roof"], pairs["roof_later"], 1.0) == 1.0
