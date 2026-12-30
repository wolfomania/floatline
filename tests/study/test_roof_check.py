import numpy as np

from study import roof_check


def test_the_saved_tables_give_the_counts_of_the_test():
    ports = roof_check.per_port()
    pooled = ports.groupby("model")[["open", "open_recognised", "closed", "closed_called_open"]]

    assert pooled.sum().loc["mean_of_15_cut_0"].tolist() == [124, 91, 231, 7]
    assert pooled.sum().loc["released_cut_0"].tolist() == [124, 84, 231, 6]
    assert pooled.sum().loc["botlek_only_cut_0"].tolist() == [124, 71, 231, 8]


def test_auc_is_one_for_a_perfect_order():
    assert roof_check.auc(np.array([0.0, 1.0, 2.0]), np.array([0, 0, 1])) == 1.0
