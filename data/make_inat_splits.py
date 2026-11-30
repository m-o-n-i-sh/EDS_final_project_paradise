"""Leakage-aware train/val/test splits for the iNaturalist disease dataset.

Three settings (columns in data/inat/splits.csv, values train / val / test / unused):
  split_random    StratifiedGroupKFold by observer: ~70 / 10 / 20. An observer's
                  observations never straddle splits (same garden, camera, habits).
  split_temporal  test = observations from TEST_YEAR; train/val = earlier years, minus
                  every observer who also appears in the test year ("unused").
  split_spatial   whole 5x5-degree map tiles held out (~20 % of observations) as test;
                  observers who also appear in test tiles are dropped from train/val.

Usage (from the repository root):
    python data/make_inat_splits.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
SEED = 0
TEST_YEAR = 2026
TILE_DEG = 5


def group_folds(labels: np.ndarray, groups: np.ndarray, n_splits: int) -> np.ndarray:
    fold = np.empty(len(labels), dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(cv.split(np.zeros(len(labels)), labels, groups)):
        fold[idx] = k
    return fold


def train_val(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Split a pool into train (~87.5 %) / val (~12.5 %) by observer."""
    fold = group_folds(labels, groups, 8)
    return np.where(fold == 0, "val", "train")


def main() -> None:
    obs = pd.read_csv(INAT_DIR / "observations.csv")
    observer = obs["observer"].fillna("unknown_" + obs["gbif_id"].astype(str)).to_numpy()
    labels = obs["label"].to_numpy()
    out = pd.DataFrame({"gbif_id": obs["gbif_id"]})

    # Random: 10 folds -> 2 test, 1 val, 7 train.
    fold = group_folds(labels, observer, 10)
    out["split_random"] = np.select([fold < 2, fold == 2], ["test", "val"], "train")

    # Temporal.
    year = pd.to_datetime(obs["date"]).dt.year.to_numpy()
    is_test = year == TEST_YEAR
    split = np.full(len(obs), "unused", dtype=object)
    split[is_test] = "test"
    pool = ~is_test & ~np.isin(observer, observer[is_test])
    split[pool] = train_val(labels[pool], observer[pool])
    out["split_temporal"] = split

    # Spatial: hold out whole map tiles.
    tile = (np.floor(obs["lat"] / TILE_DEG).astype(int).astype(str) + "_"
            + np.floor(obs["lon"] / TILE_DEG).astype(int).astype(str)).to_numpy()
    tile_fold = group_folds(labels, tile, 5)
    is_test = tile_fold == 0
    split = np.full(len(obs), "unused", dtype=object)
    split[is_test] = "test"
    pool = ~is_test & ~np.isin(observer, observer[is_test])
    split[pool] = train_val(labels[pool], observer[pool])
    out["split_spatial"] = split

    out.to_csv(INAT_DIR / "splits.csv", index=False)

    keys = obs["class_key"]
    for col in ("split_random", "split_temporal", "split_spatial"):
        counts = pd.crosstab(keys, out[col])
        print(f"\n== {col}: " + ", ".join(f"{s} {int(n)}" for s, n in out[col].value_counts().items()))
        print(counts.reindex(columns=[c for c in ("train", "val", "test", "unused") if c in counts]).to_string())
    for col in ("split_temporal", "split_spatial"):
        test_obs = set(observer[out[col] == "test"])
        train_obs = set(observer[out[col].isin(["train", "val"])])
        assert not test_obs & train_obs, f"observer leakage in {col}"
    print("\nNo observer appears on both sides of any split.")


if __name__ == "__main__":
    main()
