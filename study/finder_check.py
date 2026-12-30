"""Print the test of the released finder on 18 images of ports that are in no training set.

results/finder_finds.csv.gz holds the boxes of the model from score 0.2, also for the two images
of Rotterdam. data/accepted.csv holds the places without a listed tank that were accepted as tanks
when version 1.0 was tested on these images. results/finder_test.csv holds the counts per port,
with those of version 1.0 at the same number of wrong boxes, whose boxes are not stored.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from study import exam, scoring
from tanks import compare, score
from tanks.search import CUT_OFF

RESULTS = exam.ROOT / "results"
FINDS = RESULTS / "finder_finds.csv.gz"
BUDGETS = (20, 50, 100)
DRAWS = 4000
COUNTED, OTHER, ACCEPTED, WRONG = "counted tank", "other listed outline", "accepted place", "wrong"
KINDS = (COUNTED, OTHER, ACCEPTED, WRONG)


def finds(path: Path = FINDS) -> pd.DataFrame:
    return exam.read_finds(path)


def accepted() -> pd.DataFrame:
    return pd.read_csv(exam.DATA / "accepted.csv")


def sort_boxes(listed: pd.DataFrame, extra: pd.DataFrame, found: pd.DataFrame):
    """The score that takes each counted tank, and what each box stands on.

    The listed outlines are matched first, so an accepted place never takes their boxes.
    """
    kinds = np.full(len(found), WRONG, dtype=object)
    scores = np.append(found["score"].to_numpy(float), np.nan)
    counted = listed["counts"].to_numpy(bool)
    taken = scoring.pairs(listed, found)
    kinds[taken[(taken >= 0) & counted]] = COUNTED
    kinds[taken[(taken >= 0) & ~counted]] = OTHER
    free = np.flatnonzero(kinds == WRONG)
    second = scoring.pairs(extra, found.iloc[free])
    kinds[free[second[second >= 0]]] = ACCEPTED
    return scores[taken[counted]], kinds


def grade(places, visible, extra, found) -> pd.DataFrame:
    rows = []
    for place in places.itertuples():
        listed, more, boxes = (t[t["scene"] == place.scene] for t in (visible, extra, found))
        hits, kinds = sort_boxes(listed, more, boxes)
        scores = boxes["score"].to_numpy(float)
        by_kind = {kind: scores[kinds == kind] for kind in KINDS}
        rows.append({"scene": place.scene, "port": place.port, "hits": hits, **by_kind})
    return pd.DataFrame(rows).assign(area_km2=places["area_km2"].to_numpy())


def final_test(found: pd.DataFrame | None = None) -> pd.DataFrame:
    """The stored boxes of the released model on the test images, graded."""
    places, visible = exam.tables([exam.TEST])
    return grade(places, visible, accepted(), finds() if found is None else found)


def per_port(graded: pd.DataFrame, limit: float = CUT_OFF) -> pd.DataFrame:
    return score.at_threshold(graded, limit).groupby("port")[["tanks", "found", "wrong"]].sum()


def interval(ports: pd.DataFrame) -> tuple[float, float]:
    """95% interval of the share found, in percent, from drawing the ports again."""
    values = ports[["found", "tanks"]].to_numpy()
    picks = np.random.default_rng(0).integers(len(values), size=(DRAWS, len(values)))
    sums = values[picks].sum(axis=1)
    low, high = np.percentile(100 * sums[:, 0] / sums[:, 1], compare.INTERVAL)
    return float(low), float(high)


def curve(graded: pd.DataFrame) -> np.ndarray:
    """Percent of the tanks found when 20, 50 and 100 wrong boxes per 100 km² are allowed."""
    hits, wrong = (np.concatenate(graded[name].tolist()) for name in ("hits", WRONG))
    return 100 * score.curve(hits, wrong, graded["area_km2"].sum(), BUDGETS)


def rotterdam(found: pd.DataFrame, limit: float = CUT_OFF) -> pd.DataFrame:
    """The two images of Europoort, with the open tanks of the level test."""
    places, visible = exam.tables(["check"])
    levels = pd.read_csv(RESULTS / "level_check.csv")
    opened = levels.loc[levels["set"] == "test", "osm_id"]
    rows = []
    for place in places.itertuples():
        tanks = visible[visible["scene"] == place.scene]
        boxes = found[(found["scene"] == place.scene) & (found["score"] > limit)]
        seen = scoring.pairs(tanks, boxes) >= 0
        counted, test = tanks["counts"].to_numpy(bool), tanks["osm_id"].isin(opened).to_numpy()
        rows.append(
            {
                "image": place.scene.split("_")[2][:8],
                "tanks": counted.sum(),
                "found": (seen & counted).sum(),
                "open": test.sum(),
                "open_found": (seen & test).sum(),
                "wrong_per_100_km2": 100 * (len(boxes) - seen.sum()) / place.area_km2,
            }
        )
    return pd.DataFrame(rows)


def main():
    found = finds()
    graded = final_test(found)
    ports, area = per_port(graded), graded["area_km2"].sum()
    tanks, hit, wrong = ports.sum()
    low, high = interval(ports)
    print(f"== test: {len(graded)} images, {area:.0f} km², cut-off {CUT_OFF}")
    print(f"  found {hit} of {tanks} = {100 * hit / tanks:.1f}% ({low:.1f} to {high:.1f})")
    print(f"  wrong boxes {wrong} = {100 * wrong / area:.1f} per 100 km²")
    print("  found at 20 / 50 / 100, %:", " / ".join(f"{share:.1f}" for share in curve(graded)))
    print("== boxes above the cut-off")
    for kind in KINDS:
        print(f"  {kind}: {sum((scores > CUT_OFF).sum() for scores in graded[kind])}")
    print("== per port, with the stored counts of version 1.0 at as many wrong boxes")
    stored = pd.read_csv(RESULTS / "finder_test.csv").set_index("port")
    older = stored.filter(like="version_1")
    print(ports.join(older).loc[stored.index].to_string())
    print(ports.join(older).sum().to_string())
    print("== Rotterdam Europoort, in no training set")
    print(rotterdam(found).to_string(index=False, float_format="%.1f"))


if __name__ == "__main__":
    main()
