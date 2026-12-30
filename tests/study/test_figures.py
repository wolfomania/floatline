import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from study import figures, from_list


def test_the_roof_ring_lies_between_the_foot_and_the_top_edge():
    levels = pd.read_csv(from_list.TARGET).query("osm_id == 'w43868301'")
    tank = levels[levels["scene"].str.contains("_2024")].iloc[0]

    figure = figures.three_rings(np.zeros((721, 721)), tank)

    foot, top, roof = figure.axes[1].patches
    assert top.center[1] < roof.center[1] < foot.center[1]
    assert foot.radius - roof.radius == pytest.approx(2)


def test_tanks_without_a_reading_stay_in_the_picture():
    heights = pd.Series([3.0, 9.0])

    axis = figures.against(heights, heights + 1, pd.Series([20.0]), 1, ("photo", "radar")).axes[0]

    names = [text.get_text() for text in axis.get_legend().get_texts()]
    assert names == ["within 1 m", "level (2)", "cannot be read (1)"]
    assert axis.get_xlim()[1] == 22
