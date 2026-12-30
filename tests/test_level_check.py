import pandas as pd

from study import level_check


def test_the_saved_table_gives_the_counts_and_errors_of_the_test():
    table = pd.read_csv(level_check.TABLE)
    test = table[table["set"] == "test"].astype({"given_old": bool, "given_new": bool})

    old, new = (level_check.numbers(test, reader) for reader in level_check.READERS)

    assert (len(test), old[0], new[0]) == (82, 53, 61)
    assert (round(old[2], 2), round(new[2], 2)) == (0.97, 0.36)
    assert (round(old[3]), round(new[3])) == (51, 61)
