import numpy as np
import pandas as pd
import pytest

from tanks import patches, rings, roof

SCENE = {"scene": "ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP"}


def speckle(size: int = patches.SIZE) -> np.ndarray:
    return np.random.default_rng(0).rayleigh(1.0, (size, size)).astype("float32")


def test_the_shift_of_a_placed_image_comes_from_the_table():
    places = pd.read_csv(roof.ROOT / "data" / "places.csv").set_index("scene")
    name = places.index[0]

    assert roof.shift_of({"scene": name}, None) == (places.up[name], places.side[name])


def test_a_crop_is_scaled_to_the_radius_and_black_outside_the_close_up():
    reading = rings.Reading(0, 0, 40, 30, 5, 0.1, 0.5)

    chip = roof.crop(speckle(), reading, layover=1.6, offset=(0, 0))

    assert chip.shape == (roof.CHIP_HEIGHT, roof.CHIP_WIDTH)
    assert chip[0, 0] == 0
    assert chip[chip.shape[0] // 2, chip.shape[1] // 2] > 0


def test_matched_grey_values_keep_their_order_and_leave_black_black():
    chip = np.array([[0, 10], [20, 30]], "uint8")

    out = roof.matched(chip)

    assert out[0, 0] == 0
    assert out[0, 1] < out[1, 0] < out[1, 1]


def stand_in(seen: list, score: float = 1.0):
    """A network that keeps the sizes of the crops it was given and gives them one score."""

    def logits(chips, sizes):
        seen.append((chips.shape, sizes))
        return np.full(len(chips), score)

    return lambda weights: logits


def test_rows_of_the_tank_list_get_a_roof_type(monkeypatch):
    tanks = pd.read_csv(roof.ROOT / "data" / "tank_list_rotterdam.csv")
    tanks = tanks[tanks["port"] == "Europoort"].head(2)
    shown, hidden, seen = speckle(1001), np.zeros((1001, 1001), "float32"), []
    cuts = [(shown, 1.6, 0, 0), (hidden, 1.6, 0, 0)]
    monkeypatch.setattr(patches, "cut", lambda scene, lons, lats, size=None: cuts)
    monkeypatch.setattr(roof, "network", stand_in(seen))

    answer = roof.read(SCENE, tanks)

    assert answer["osm_id"].tolist() == tanks["osm_id"].tolist()
    assert answer["top"].tolist() == ["open", "unclear"]
    assert np.isnan(answer["score"][1])
    [(shape, sizes)] = seen
    assert shape == (1, roof.CHIP_HEIGHT, roof.CHIP_WIDTH)
    assert sizes.shape == (1, 5)


def test_an_image_without_tanks_leaves_every_roof_unclear(monkeypatch):
    hidden = [(np.zeros((patches.SIZE, patches.SIZE), "float32"), 1.6, 0, 0)]
    monkeypatch.setattr(patches, "cut", lambda scene, lons, lats, size=None: hidden)
    monkeypatch.setattr(roof, "network", stand_in([]))
    tanks = pd.DataFrame({"osm_id": ["a"], "lon": 4.1, "lat": 51.9, "radius": 20.0})

    answer = roof.read({"scene": "an image without a stored shift"}, tanks)

    assert answer["top"].tolist() == ["unclear"]


def test_missing_weights_stop_the_reading_before_the_image_is_opened(monkeypatch, tmp_path):
    monkeypatch.setattr(patches, "cut", lambda *_: pytest.fail("the image was opened"))

    with pytest.raises(FileNotFoundError, match="roof.pth"):
        roof.read(SCENE, None, tmp_path / "roof.pth")


def test_the_saved_weights_give_one_score_per_crop(tmp_path):
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    body = torchvision.models.resnet18()
    body.fc = torch.nn.Identity()
    head = torch.nn.Linear(517, 1)
    torch.save({"body": body.state_dict(), "head": head.state_dict()}, tmp_path / "roof.pth")
    chips = np.stack([(speckle(196)[:, :112] * 50).astype("uint8")] * 2)
    sizes = roof.scalars([20, 20], [15, 15], [1.6, 1.6])

    scores = roof.network(tmp_path / "roof.pth")(chips, sizes)

    assert scores.shape == (2,)
    assert scores[0] == pytest.approx(scores[1])
