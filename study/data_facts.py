"""Compute the numbers of docs/data.md and save them in experiments/data_page/results.json."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from study import explore
from study.halves import fold as half_fold
from tanks import dataset, score, tiles
from tanks.render import PIXEL

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "experiments" / "data_page" / "results.json"
NEW_PORTS = "cc64e83"
BUDGETS = (20, 50, 100)
FEW = 5
SEED = 0


def split(found: pd.DataFrame, inside: pd.Series, column: str) -> dict:
    """Share found in a group and in the rest, and the ports where the group does worse."""
    parts = [found[inside].groupby("port")[column], found[~inside].groupby("port")[column]]
    means = pd.concat([part.mean() for part in parts], axis=1, keys=["in", "out"])
    counts = pd.concat([part.size() for part in parts], axis=1, keys=["in", "out"])
    both = means[(counts >= FEW).all(axis=1)]
    return {
        "tanks": int(inside.sum()),
        "in": share(found[inside][column]),
        "out": share(found[~inside][column]),
        "ports": len(both),
        "lower": int((both["in"] < both["out"]).sum()),
        "higher": int((both["in"] > both["out"]).sum()),
        "mean_gap": round(100 * float((both["in"] - both["out"]).mean()), 1) if len(both) else None,
    }


def share(values: pd.Series) -> float:
    return round(100 * float(values.mean()), 1)


def gain_without(scores: pd.Series, wrong, area: float, budget: int, ports, part: float) -> int:
    """Tanks gained when a part of the wrong boxes of some ports is removed."""
    chosen = wrong[wrong["port"].isin(ports)]
    cut = score.cut_off(wrong["score"].to_numpy(), area, budget)
    groups = [chosen[chosen["score"] > cut], chosen[chosen["score"] <= cut]]
    gone = [index for g in groups for index in g.sample(frac=part, random_state=SEED).index]
    lower = score.cut_off(wrong.drop(index=gone)["score"].to_numpy(), area, budget)
    return int((scores > lower).sum() - (scores > cut).sum())


def read_boxes(folder: Path, scene: str) -> tuple[np.ndarray, np.ndarray, int]:
    with np.load(folder / f"{scene}.npz") as saved:
        return saved["boxes"], saved["owner"], len(saved["corners"])


def tile_facts(folder: Path, scenes: pd.DataFrame) -> dict:
    counts, widths, cut, total = [], [], 0, 0
    for scene in scenes["scene"]:
        boxes, owner, number = read_boxes(folder, scene)
        counts.append(np.bincount(owner, minlength=number))
        widths.append(boxes[:, 2] - boxes[:, 0])
        cut += int(((boxes <= 0) | (boxes >= tiles.TILE)).any(1).sum())
        total += len(boxes)
    counts = np.concatenate(counts)
    return {
        "tiles": len(counts),
        "boxes": total,
        "empty_share": round(100 * float((counts == 0).mean()), 1),
        "boxes_per_tile": round(float(counts.mean()), 1),
        "most_boxes": int(counts.max()),
        "cut_share": round(100 * cut / total, 1),
        "width_first_percentile_px": round(float(np.percentile(np.concatenate(widths), 1)), 1),
    }


def labelled_tanks(tanks: pd.DataFrame) -> pd.DataFrame:
    return tanks[
        (tanks["role"] == "train") & ~tanks["rejected"] & (tanks["diameter"] >= dataset.SMALLEST)
    ]


def overview(tanks: pd.DataFrame, scenes: pd.DataFrame) -> dict:
    scenes = scenes[scenes["role"] == "train"]
    chosen = tanks[tanks["scene"].isin(scenes["scene"])]
    counted = chosen[chosen["counts"]]
    boxes = labelled_tanks(chosen)
    return {
        "images": len(scenes),
        "ports": int(scenes["port"].nunique()),
        "area_km2": round(float(scenes["area_km2"].sum())),
        "counted": len(counted),
        "distinct": int(counted["osm_id"].nunique()),
        "median_diameter_m": round(float(counted["diameter"].median()), 1),
        "incidence": [round(float(v)) for v in scenes["incidence"].agg(["min", "max"])],
        "counted_under_30_m": share(counted["diameter"] < 30),
        "boxes_under_20_m": share(boxes["diameter"] < 20),
        "counted_above_35_degrees": int((counted["incidence"] > 35).sum()),
    }


def grey(images: pd.DataFrame) -> dict:
    train = images[images["role"] == "train"]
    columns = ["median", "p75", "p95", "tile_std", "flat_spread", "floor"]
    result = {}
    for satellite, group in train.groupby("satellite"):
        result[satellite] = group[columns].median().round(1).to_dict()
        result[satellite]["median_range"] = [group["median"].min(), group["median"].max()]
        result[satellite]["flat_images"] = int(group["flat_spread"].notna().sum())
    umbra = train[train["satellite"] == "Umbra"]
    toned = umbra[[f"toned_{column}" for column in columns]].median().round(1)
    result["Umbra toned"] = {key.removeprefix("toned_"): value for key, value in toned.items()}
    result["Umbra toned"]["flat_images"] = int(umbra["toned_flat_spread"].notna().sum())
    result["tune"] = images[images["role"] == "tune"][columns].iloc[0].round(1).to_dict()
    return result


def flat_with_floor(folder: Path, scenes: pd.DataFrame) -> dict:
    """Grain over flat patches when patches with pixels at the lowest level are kept."""
    values = {}
    for scene in scenes[scenes["role"] == "train"].itertuples():
        stack = explore.sampled(explore.read_tiles(folder, scene.scene)["pixels"])
        shown = {scene.satellite: stack}
        if scene.satellite == "Umbra":
            shown["Umbra toned"] = explore.flatten(stack, explore.UMBRA_SLOPE)
        for name, pixels in shown.items():
            side = pixels.shape[1] // explore.PATCH
            parts = pixels.reshape(len(pixels), side, explore.PATCH, side, explore.PATCH)
            parts = parts.swapaxes(2, 3).reshape(-1, explore.PATCH, explore.PATCH)
            parts = parts[parts.min((1, 2)) > 0].astype("float32")
            mean, spread = parts.mean((1, 2)), parts.std((1, 2))
            flat = spread[(mean >= explore.FLAT_BAND[0]) & (mean < explore.FLAT_BAND[1])]
            if len(flat) >= explore.MIN_PATCHES:
                values.setdefault(name, []).append(float(np.percentile(flat, 10)))
    return {name: round(float(np.median(found)), 1) for name, found in values.items()}


def contrasts(folder: Path, tanks: pd.DataFrame) -> pd.Series:
    """Tank minus surrounding ground, from the first tile that holds the whole tank."""
    values = {}
    seen = tanks["role"].isin(["train", "tune"])
    chosen = tanks[tanks["counts"] & (tanks["satellite"] == "ICEYE") & seen]
    for scene, here in chosen.groupby("scene"):
        saved = explore.read_tiles(folder, scene)
        boxes = explore.full_boxes(here)
        cuts = {}
        for index, tile, is_cut in explore.tile_members(boxes, saved["corners"]):
            cuts.setdefault(index, []).append((is_cut, tile))
        for index, (name, tank) in enumerate(here.iterrows()):
            if index not in cuts:
                continue
            tile = min(cuts[index], key=lambda member: member[0])[1]
            top, left = saved["corners"][tile]
            box = boxes[index] - [left, top, left, top]
            looks = explore.tank_looks(saved["pixels"][tile], box, tank["radius"])
            values[name] = looks["contrast"]
    return pd.Series(values)


def halves(tanks: pd.DataFrame, contrast: pd.Series) -> dict:
    fold = pd.read_csv(ROOT / "data" / "folds.csv").set_index("port")["fold"]
    counted = tanks[tanks["counts"] & (tanks["satellite"] == "ICEYE")]
    parts = {
        f"half {index}": counted[
            (counted["role"] == "train") & (counted["port"].map(fold) == index)
        ]
        for index in (0, 1)
    }
    parts["tune"] = counted[counted["role"] == "tune"]
    return {
        name: {
            "tanks": len(part),
            "median_diameter_m": round(float(part["diameter"].median())),
            "under_30_m": share(part["diameter"] < 30),
            "median_gap_m": round(float(part["gap_m"].median())),
            "median_contrast": round(float(contrast.reindex(part.index).median()), 1),
        }
        for name, part in parts.items()
    }


def shares_of_halves(folder: Path, scenes: pd.DataFrame, data: dict) -> dict:
    """Part of Umbra and of Antwerp in what each half model trains on."""
    frozen = pd.read_csv(ROOT / "data" / "folds.csv")
    rows = scenes.to_dict("records")
    result = {}
    for index in (0, 1):
        chosen, _ = half_fold(
            rows, data["visible"], data["places"], index, ["ICEYE", "Umbra"], frozen
        )
        table = scenes[scenes["scene"].isin(chosen["train"])][["scene", "port", "satellite"]]
        sizes = [read_boxes(folder, scene) for scene in table["scene"]]
        table = table.assign(tiles=[n for _, _, n in sizes], boxes=[len(b) for b, _, _ in sizes])
        umbra, antwerp = table["satellite"] == "Umbra", table["port"] == "Antwerp"
        result[f"half {index}"] = {
            f"{name}_{key}": round(100 * float(table[mask][key].sum() / table[key].sum()), 1)
            for name, mask in (("umbra", umbra), ("antwerp", antwerp))
            for key in ("tiles", "boxes")
        }
    return result


def outliers(tanks: pd.DataFrame, images: pd.DataFrame, scenes: pd.DataFrame) -> dict:
    counted = tanks[(tanks["role"] == "train") & tanks["counts"]]
    large = counted[counted["diameter"] > 100]
    pairs = explore.overlapping_pairs(tanks)
    train = images[images["role"] == "train"]
    far = {}
    for satellite, group in train.groupby("satellite"):
        for column in ("median", "tile_std", "flat_spread"):
            values = group[column].dropna()
            ports = group.loc[values[explore.outlying(values)].index, "port"]
            far[f"{satellite} {column}"] = sorted(ports)
    per_image = counted[counted["satellite"] == "ICEYE"]["scene"].value_counts()
    iceye = scenes[(scenes["role"] == "train") & (scenes["satellite"] == "ICEYE")]
    per_image = per_image.reindex(iceye["scene"]).fillna(0)
    ports = iceye.set_index("scene")["port"]
    return {
        "counted_views": len(counted),
        "over_100_m": large.groupby(["satellite", "port"]).size().reset_index().values.tolist(),
        "over_100_m_distinct": large.groupby("satellite")["osm_id"].nunique().to_dict(),
        "widest_m": round(float(counted["diameter"].max())),
        "overlapping": pairs.groupby(["satellite", "port"]).size().reset_index().values.tolist(),
        "overlapping_distinct": pairs.groupby("satellite")["pair"].nunique().to_dict(),
        "far_images": far,
        "tanks_median_image": float(per_image.median()),
        "tanks_most": [[ports[s], int(n)] for s, n in per_image.nlargest(6).items()],
    }


def miss_facts(found: pd.DataFrame) -> dict:
    missed = {b: found[~found[f"found_{b}"]] for b in BUDGETS}
    worst = missed[50]["port"].value_counts().head(3)
    repeated = found.groupby("osm_id")["found_50"].agg(["size", "sum"])
    repeated = repeated[repeated["size"] > 1]
    partly = (repeated["sum"] > 0) & (repeated["sum"] < repeated["size"])
    return {
        "tanks": len(found),
        "found": {str(b): share(found[f"found_{b}"]) for b in BUDGETS},
        "missed": {str(b): len(missed[b]) for b in BUDGETS},
        "worst_images_at_50": worst.to_dict(),
        "worst_share": {
            str(b): round(100 * float(missed[b]["port"].isin(worst.index).mean())) for b in BUDGETS
        },
        "missed_without_box": int(missed[50]["score"].isna().sum()),
        "missed_below_cut": int(missed[50]["score"].notna().sum()),
        "repeated_tanks": len(repeated),
        "repeated_found_every_time": int((repeated["sum"] == repeated["size"]).sum()),
        "repeated_found_sometimes": int(partly.sum()),
    }


def group_facts(found: pd.DataFrame) -> dict:
    groups = {
        "covered": found["hidden"] > 0.5,
        "gap_under_8_m": found["gap_m"] < 8,
        "under_30_m": found["diameter"] < 30,
    }
    result = {
        name: {str(b): split(found, inside, f"found_{b}") for b in BUDGETS}
        for name, inside in groups.items()
    }
    result["20_to_25_m_at_50"] = share(found[found["diameter"].between(20, 25, "left")]["found_50"])
    result["modes_at_50"] = {
        mode: [len(part), share(part["found_50"]), part[~part["found_50"]]["port"].mode().tolist()]
        for mode, part in found.groupby("mode")
    }
    return result


def wrong_facts(found, wrong, limit: float, places: pd.DataFrame, port: pd.Series) -> dict:
    area = places["area_km2"].sum()
    above = wrong[wrong["score"] > limit]
    rate = 100 * above["scene"].value_counts() / places.set_index("scene")["area_km2"]
    removal = {
        name: {
            str(b): gain_without(found["score"], wrong, area, b, ["Los Angeles"], part)
            for b in BUDGETS
        }
        for name, part in (("all of Los Angeles", 1.0), ("half of Los Angeles", 0.5))
    }
    return {
        "wrong_at_50": len(above),
        "wrong_by_port_at_50": above["port"].value_counts().head(5).to_dict(),
        "wrong_per_100_km2_median": round(float(rate.reindex(places["scene"]).fillna(0).median())),
        "wrong_per_100_km2_top": [[port[s], round(float(v))] for s, v in rate.nlargest(5).items()],
        "gain_from_removing_wrong": removal,
    }


def model_facts(data: dict, tanks: pd.DataFrame) -> dict:
    places, finds = explore.held_out(data)
    outcome, wrong, limits = explore.outcomes(places, data["visible"], finds)
    found = outcome.merge(tanks, on=["scene", "osm_id"], how="left")
    port = data["scenes"].set_index("scene")["port"]
    wrong = wrong.assign(port=wrong["scene"].map(port))
    return {
        **miss_facts(found),
        **group_facts(found),
        **wrong_facts(found, wrong, limits[50], places, port),
    }


def missed_at_50(data: dict) -> set:
    places, finds = explore.held_out(data)
    outcome, _, _ = explore.outcomes(places, data["visible"], finds)
    return set(map(tuple, outcome[~outcome["found_50"]][["scene", "osm_id"]].to_numpy()))


def earlier_misses(data: dict) -> dict:
    """Tanks missed with labels version 2, and how many of the present misses are among them."""
    before = missed_at_50(explore.load(explore.scoring.LABEL_COMMIT))
    return {"version_2": len(before), "shared": len(before & missed_at_50(data))}


def training_curves() -> dict:
    rows = []
    for name in ("base", "base_seed_1", "base_seed_2"):
        table = pd.read_csv(ROOT / "results" / "training" / f"{name}.csv")
        for _, epochs in table.groupby("half"):
            best = int(epochs["map_50_95"].to_numpy().argmax())
            rows.append(
                {
                    "last_loss": epochs["train_loss"].iloc[-1],
                    "first_loss": epochs["train_loss"].iloc[0],
                    "best_epoch": best + 1,
                    "slip": epochs["map_50_95"].iloc[best] - epochs["map_50_95"].iloc[-1],
                }
            )
    table = pd.DataFrame(rows)
    return {
        key: [round(float(table[key].min()), 3), round(float(table[key].max()), 3)] for key in table
    }


def set_facts(folder: Path, new_folder: Path, data: dict, tanks: pd.DataFrame) -> dict:
    """The overview of each satellite and of both sets of Umbra ports, and their tiles."""
    later = explore.load(NEW_PORTS)
    later_tanks = explore.tank_table(later)
    scenes = data["scenes"]
    train = scenes[scenes["role"] == "train"]
    new = later["scenes"][~later["scenes"]["scene"].isin(scenes["scene"])]
    result = {"overview": {}, "tiles": {}}
    for satellite in ("ICEYE", "Umbra"):
        chosen = train[train["satellite"] == satellite]
        result["overview"][satellite] = overview(tanks, chosen)
        result["tiles"][satellite] = tile_facts(folder, chosen)
    umbra = later["scenes"][later["scenes"]["satellite"] == "Umbra"]
    result["overview"]["Umbra, 11 ports"] = overview(later_tanks, umbra)
    result["overview"]["new ports"] = overview(later_tanks, new)
    result["tiles"]["new ports"] = tile_facts(new_folder, new)
    return result


def balance_facts(folder: Path, scenes: pd.DataFrame, counted: pd.DataFrame) -> dict:
    train = scenes[scenes["role"] == "train"]
    by_port = counted.groupby("port").size()
    boxes = pd.Series({s: len(read_boxes(folder, s)[0]) for s in train["scene"]})
    boxes = boxes.groupby(train.set_index("scene")["port"]).sum()
    iceye_ports = set(train[train["satellite"] == "ICEYE"]["port"])
    iceye = counted[counted["satellite"] == "ICEYE"]
    missing = 0
    for scene, here in counted.groupby("scene"):
        corners = explore.read_tiles(folder, scene)["corners"]
        members = explore.tile_members(explore.full_boxes(here), corners)
        missing += len(here) - len({index for index, _, _ in members})
    return {
        "ports": {
            port: {"counted": int(by_port.get(port, 0)), "boxes": int(boxes[port])}
            for port in ("Antwerp", "Hamburg", "Jebel Ali")
        },
        "iceye_ports_without_counted_tank": len(iceye_ports - set(counted["port"])),
        "modes": {
            mode: [int((train["mode"] == mode).sum()), int((iceye["mode"] == mode).sum())]
            for mode in sorted(train[train["satellite"] == "ICEYE"]["mode"].unique())
        },
        "counted_tanks_in_no_tile": int(missing),
    }


def label_facts(tanks: pd.DataFrame) -> dict:
    rejected = tanks[tanks["rejected"] & (tanks["satellite"] == "ICEYE")]
    near = tanks[tanks["role"].isin(["train", "tune"]) & tanks["counts"]]
    near = near[~near["rejected"] & (near["ratio"] < 0.7)]
    boxes = labelled_tanks(tanks)
    los_angeles = tanks[(tanks["role"] == "train") & (tanks["port"] == "Los Angeles")]
    return {
        "rejected_iceye_rows": len(rejected),
        "rejected_by_port": rejected["port"].value_counts().head(3).to_dict(),
        "counted_close_pairs": near.groupby("satellite").size().to_dict(),
        "added_boxes": boxes[~boxes["mapped"]].groupby("satellite").size().to_dict(),
        "los_angeles_outlines": int(los_angeles[los_angeles["mapped"]]["osm_id"].nunique()),
        "duplicate_outlines": len(pd.read_csv(ROOT / "data" / "duplicates.csv")),
    }


def facts(folder: Path, new_folder: Path) -> dict:
    data = explore.load()
    tanks = explore.tank_table(data)
    scenes = data["scenes"]
    images = explore.image_table(folder, scenes)
    views = explore.views_per_tank(folder, tanks).groupby("satellite")["views"].mean()
    counted = tanks[(tanks["role"] == "train") & tanks["counts"]]
    return {
        **set_facts(folder, new_folder, data, tanks),
        **balance_facts(folder, scenes, counted),
        **label_facts(tanks),
        "views_per_tank": views.round(1).to_dict(),
        "grey": grey(images),
        "grain_with_lowest_level": flat_with_floor(folder, scenes),
        "halves": halves(tanks, contrasts(folder, tanks)),
        "share_in_half_models": shares_of_halves(folder, scenes, data),
        "tune_images": scenes[scenes["role"] == "tune"]["mode"].tolist(),
        "outliers": outliers(tanks, images, scenes),
        "model": model_facts(data, tanks),
        "earlier_misses_at_50": earlier_misses(data),
        "base_training": training_curves(),
        "pixel_m": PIXEL,
    }


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", type=Path, help="tiles of labels version 3")
    parser.add_argument("new_tiles", type=Path, help="tiles of the eight new Umbra ports")
    options = parser.parse_args(arguments)
    RESULT.parent.mkdir(exist_ok=True)
    result = facts(options.tiles, options.new_tiles)
    RESULT.write_text(json.dumps(result, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
