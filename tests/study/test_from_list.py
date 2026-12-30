import pandas as pd

from study import from_list


def test_the_saved_levels_are_those_of_the_test():
    saved = pd.read_csv(from_list.TARGET)
    tested = pd.read_csv(from_list.ROOT / "results" / "level_check.csv")
    tested = tested[tested["set"] != "development"]
    both = tested.merge(saved, left_on=["image", "osm_id"], right_on=["scene", "osm_id"])

    assert len(both) == len(tested)
    assert (both["given_new"].eq(True) == (both["status"] == "level")).all()
    read = both[both["status"] == "level"]
    assert (read["level"] - read["level_new"]).abs().max() < 0.01


def test_the_roof_type_is_that_of_the_photo_nearest_to_the_image():
    tanks = pd.DataFrame({"top": ["open", "closed"], "later_top": ["closed", None]})

    assert from_list.listed(tanks, "top")["top"].tolist() == ["open", "closed"]
    assert from_list.listed(tanks, "later_top")["top"].tolist() == ["closed", "unclear"]
