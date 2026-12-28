import numpy as np

from tanks import baseline


def scene():
    rng = np.random.default_rng(3)
    image = np.clip(rng.normal(90, 12, (900, 900)), 1, 255)
    rows, cols = np.indices(image.shape)
    for row, col, radius in ((300, 300, 40), (600, 640, 60)):
        gap = np.hypot(rows - row, cols - col)
        image[gap < radius] = 40
        image[(np.abs(gap - radius) < 2) & (rows < row - radius * 0.5)] = 230
    return image.astype("uint8")


def test_bright_rings_are_found_with_their_size():
    found = baseline.search(scene(), pixel=0.5).nlargest(2, "score")
    places = sorted(zip(found["row"], found["col"], found["radius"], strict=True))
    for (row, col, radius), expected in zip(places, [(300, 300, 40), (600, 640, 60)], strict=True):
        assert abs(row - expected[0]) < 8
        assert abs(col - expected[1]) < 8
        assert abs(radius - expected[2]) <= 6


def test_an_empty_picture_gives_nothing():
    assert baseline.search(np.zeros((700, 700), "uint8"), pixel=0.5).empty


def test_searching_block_by_block_changes_nothing(monkeypatch):
    whole = baseline.search(scene(), pixel=0.5)
    monkeypatch.setattr(baseline, "BLOCK", 256)
    blocks = baseline.search(scene(), pixel=0.5)
    columns = ["row", "col", "radius"]
    assert blocks[columns].to_numpy().tolist() == whole[columns].to_numpy().tolist()
    assert np.allclose(blocks["score"], whole["score"], atol=1e-5)
