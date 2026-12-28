import pandas as pd

from tanks import data_facts


def tanks(found, inside, port):
    return pd.DataFrame({"found_50": found, "inside": inside, "port": port})


def test_split_compares_the_group_with_the_rest_inside_each_port():
    found = [False] * 5 + [True] * 5 + [True] * 5 + [False] * 5
    inside = ([True] * 5 + [False] * 5) * 2
    table = tanks(found, inside, ["a"] * 10 + ["b"] * 10)

    result = data_facts.split(table, table["inside"], "found_50")

    assert (result["tanks"], result["in"], result["out"]) == (10, 50.0, 50.0)
    assert (result["ports"], result["lower"], result["higher"]) == (2, 1, 1)


def test_split_leaves_out_ports_with_few_tanks_in_a_group():
    table = tanks([True] * 4 + [False] * 6, [True] * 4 + [False] * 6, ["a"] * 10)

    assert data_facts.split(table, table["inside"], "found_50")["ports"] == 0


def test_removing_wrong_boxes_lowers_the_cut_off_and_finds_more():
    scores = pd.Series([0.9, 0.5, 0.3])
    wrong = pd.DataFrame({"score": [0.8, 0.6, 0.4], "port": ["a", "b", "b"]})

    gain = data_facts.gain_without(scores, wrong, 100.0, 1, ["a"], 1.0)

    assert gain == 1
