from study import level_check


def test_the_saved_table_gives_the_counts_and_errors_of_the_test():
    test = level_check.saved().query("set == 'test'")

    old, new = (level_check.numbers(test, reader) for reader in level_check.READERS)

    assert (len(test), old[0], new[0]) == (82, 53, 61)
    assert (round(old[2], 2), round(new[2], 2)) == (0.97, 0.36)
    assert (round(old[3]), round(new[3])) == (51, 61)


def test_the_table_of_answers_compares_the_readers_with_answers_without_an_image():
    table = level_check.answers(level_check.saved().query("set == 'test'"))

    assert table["levels"].tolist() == [61, 53, 61, 61, 61, 61]
    assert table["within 1 m, %"].round().tolist() == [61, 51, 33, 34, 34, 33]
