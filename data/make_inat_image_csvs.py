"""Write per-photo CSVs so train.py / evaluate.py can train the image model on iNaturalist.

For each split setting (random / temporal / spatial) writes
    data/inat/image_splits/<setting>/{train,val,test}.csv   image_path, label, class_name, gbif_id
    data/inat/image_splits/<setting>/classes.json
Training rows use every downloaded photo of an observation (extra views = free augmentation);
val/test rows use only the first photo, so each observation is scored exactly once.
Weather is not required here (the image model only needs photos); fusion.py restricts every
comparison to observations that have all inputs, so all models are scored on the same set.

Usage (from the repository root, after download_images.py and fetch_weather.py):
    python data/make_inat_image_csvs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"


def main() -> None:
    obs = pd.read_csv(INAT_DIR / "observations.csv")
    photos = pd.read_csv(INAT_DIR / "photos.csv")
    splits = pd.read_csv(INAT_DIR / "splits.csv")
    class_names = list(json.loads((INAT_DIR / "classes.json").read_text()))

    with_photo0 = set(photos.loc[photos["photo_index"] == 0, "gbif_id"])
    keep = obs[obs["gbif_id"].isin(with_photo0)]
    print(f"{len(keep)}/{len(obs)} observations have their first photo")

    rows = photos.merge(keep[["gbif_id", "label", "class_key"]], on="gbif_id").rename(columns={"class_key": "class_name"})
    rows = rows.merge(splits, on="gbif_id")
    for setting in ("random", "temporal", "spatial"):
        out_dir = INAT_DIR / "image_splits" / setting
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "classes.json").write_text(json.dumps(class_names, indent=2))
        col = f"split_{setting}"
        for split in ("train", "val", "test"):
            part = rows[rows[col] == split]
            if split != "train":
                part = part[part["photo_index"] == 0]
            part[["image_path", "label", "class_name", "gbif_id", "photo_index"]].to_csv(out_dir / f"{split}.csv", index=False)
        sizes = {s: len(pd.read_csv(out_dir / f"{s}.csv")) for s in ("train", "val", "test")}
        print(f"{setting:9s} photos: {sizes}")


if __name__ == "__main__":
    main()
