import pandas as pd

from tanks import finder

DATA = finder.SCENES.parent
RESULTS = DATA.parent / "results"


def test_the_europoort_table_holds_the_tanks_of_the_committed_levels():
    wanted = pd.read_csv(DATA / "europoort_tanks.csv")
    levels = pd.read_csv(RESULTS / "levels_europoort.csv")
    mapped = pd.read_csv(DATA / "tanks.csv")

    assert set(levels["osm_id"]) <= set(wanted["osm_id"])
    same = mapped[mapped["osm_id"].isin(wanted["osm_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(wanted, same, check_dtype=False)
