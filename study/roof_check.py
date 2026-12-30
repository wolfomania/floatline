"""Print the test of the roof type on four ports the models were not trained on.

results/roof_check.csv holds one row per tank of Los Angeles, Barcelona and Lisbon with its
photo label and scores. The photos of Durban have no published terms, so
results/roof_check_counts.csv holds its counts only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODELS = {
    "mean_of_15": ("mean_of_15", -3.2291),
    "mean_of_15_cut_0": ("mean_of_15", 0.0),
    "botlek_only": ("botlek_only", -1.4018),
    "botlek_only_cut_0": ("botlek_only", 0.0),
    "ring_rule": ("ring_rule", 0.1993),
    "tank_size": ("tank_size", 61.35),
    "released_cut_0": ("released", 0.0),
}
DRAWS = 4000


def auc(score: np.ndarray, opened: np.ndarray) -> float:
    count = opened.sum()
    if count in (0, len(opened)):
        return np.nan
    ranks = rankdata(score)[opened == 1].sum()
    return float((ranks - count * (count + 1) / 2) / (count * (len(opened) - count)))


def per_port() -> pd.DataFrame:
    tanks = pd.read_csv(RESULTS / "roof_check.csv")
    rows = []
    for port, part in tanks.groupby("port"):
        opened = part["open"].to_numpy()
        for model, (column, cut) in MODELS.items():
            score = part[column].to_numpy(float)
            rows.append(
                {
                    "port": port,
                    "model": model,
                    "auc": auc(score, opened),
                    "open": int(opened.sum()),
                    "open_recognised": int((score[opened == 1] > cut).sum()),
                    "closed": int((opened == 0).sum()),
                    "closed_called_open": int((score[opened == 0] > cut).sum()),
                }
            )
    counts = pd.read_csv(RESULTS / "roof_check_counts.csv").drop(columns="cut")
    return pd.concat([pd.DataFrame(rows), counts], ignore_index=True)


def interval(hits: pd.Series, totals: pd.Series) -> str:
    """Share over all ports with its bootstrap interval, tanks drawn inside each port."""
    random = np.random.default_rng(1)
    drawn = sum(
        random.binomial(total, hit / total, DRAWS)
        for hit, total in zip(hits, totals, strict=True)
        if total
    )
    low, high = 100 * np.percentile(drawn / totals.sum(), [2.5, 97.5])
    share = 100 * hits.sum() / totals.sum()
    return f"{hits.sum()}/{totals.sum()} = {share:.0f}% ({low:.0f}-{high:.0f})"


def main():
    ports = per_port()
    print(ports.to_string(index=False, float_format="%.3f"))
    print("== all four ports")
    for model in MODELS:
        part = ports[ports["model"] == model]
        print(
            f"  {model}: open recognised {interval(part['open_recognised'], part['open'])}"
            f" | closed called open {interval(part['closed_called_open'], part['closed'])}"
        )


if __name__ == "__main__":
    main()
