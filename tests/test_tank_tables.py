import pandas as pd

from tanks import search

DATA = search.SCENES.parent
RESULTS = DATA.parent / "results"


def test_the_europoort_table_holds_the_tanks_of_the_committed_levels():
    wanted = pd.read_csv(DATA / "europoort_tanks.csv")
    levels = pd.read_csv(RESULTS / "levels_europoort.csv")
    mapped = pd.read_csv(DATA / "tanks.csv")

    assert set(levels["osm_id"]) <= set(wanted["osm_id"])
    same = mapped[mapped["osm_id"].isin(wanted["osm_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(wanted, same, check_dtype=False)


def test_every_value_of_the_tank_list_has_a_source_and_a_date():
    listed = pd.read_csv(DATA / "tank_list_rotterdam.csv")

    assert listed["osm_id"].is_unique
    assert set(listed["top"]) == {"open", "closed", "unclear"}
    for value in ("radius", "ground", "rim", "top"):
        given = listed[value].notna() & (listed["top_source"] != "not read")
        assert listed.loc[given, [f"{value}_source", f"{value}_date"]].notna().all().all()


def test_the_listed_basins_are_water_in_the_table():
    listed = pd.read_csv(DATA / "water_basins.csv")["osm_id"]
    mapped = pd.read_csv(DATA / "tanks.csv").set_index("osm_id")

    assert mapped.loc[listed, "is_water"].all()
