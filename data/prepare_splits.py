"""Build clean, verified split CSVs from the original project's train/val/test split.

What this fixes (relative to ../datasets/*/annotations.csv):
  1. Class names. The original labels were assigned in sorted-folder order, but
     ../configs/config.yaml lists class names in a different order, so every
     per-class report was mislabelled. Here each image's class is recovered
     from the PlantVillage source folder it was copied from, and checked
     against the stored integer label.
  2. Cross-split duplicates. Byte-identical images that appear in train and
     also in val/test are removed from val/test (leakage).
  3. Synthetic columns. weather_sequence / risk_level / image_quality were
     np.random noise and are dropped.

The split itself (which image is in train/val/test) is kept unchanged so that
numbers stay comparable with the original runs.

Usage (from the repository root):
    python data/prepare_splits.py
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

PAVAN_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = PAVAN_DIR / "data" / "legacy_plantvillage"
SOURCE_DIR = DATASETS_DIR / "PlantVillage" / "PlantVillage"
OUT_DIR = PAVAN_DIR / "data" / "splits"
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    # Class list exactly as tools/prepare_plantvillage.py derived it (sorted folder names).
    class_names = sorted(
        d.name for d in SOURCE_DIR.iterdir() if d.is_dir() and d.name != "PlantVillage"
    )
    class_to_id = {name: i for i, name in enumerate(class_names)}

    filename_to_class = {}
    for name in class_names:
        for f in (SOURCE_DIR / name).iterdir():
            if f.suffix.lower() in IMAGE_EXTS:
                if f.name in filename_to_class:
                    raise RuntimeError(f"Filename {f.name} appears in two class folders")
                filename_to_class[f.name] = name

    frames = {}
    for split in SPLITS:
        df = pd.read_csv(DATASETS_DIR / split / "annotations.csv", usecols=["image_path", "disease_label"])
        df["class_name"] = df["image_path"].map(lambda p: filename_to_class.get(Path(p).name))
        if df["class_name"].isna().any():
            missing = df.loc[df["class_name"].isna(), "image_path"].head().tolist()
            raise RuntimeError(f"{split}: images not found in source folders, e.g. {missing}")
        df["label"] = df["class_name"].map(class_to_id)
        mismatched = int((df["label"] != df["disease_label"]).sum())
        if mismatched:
            raise RuntimeError(f"{split}: {mismatched} stored labels disagree with source folder")
        df["md5"] = [md5(DATASETS_DIR / p) for p in df["image_path"]]
        frames[split] = df[["image_path", "label", "class_name", "md5"]]

    # Remove val/test images that are byte-identical to an image in an earlier split.
    report = {"class_names": class_names, "removed_cross_split_duplicates": {}, "label_conflicts": []}
    seen = {}
    for split in SPLITS:
        df = frames[split]
        if split != "train":
            leaked = df["md5"].isin(seen)
            report["removed_cross_split_duplicates"][split] = df.loc[leaked, "image_path"].tolist()
            frames[split] = df = df.loc[~leaked].reset_index(drop=True)
        for h, cls in zip(df["md5"], df["class_name"]):
            seen.setdefault(h, cls)

    # Flag identical images carrying different labels (label noise in the source data).
    classes_by_hash = defaultdict(set)
    for df in frames.values():
        for h, cls in zip(df["md5"], df["class_name"]):
            classes_by_hash[h].add(cls)
    report["label_conflicts"] = [sorted(c) for c in classes_by_hash.values() if len(c) > 1]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, df in frames.items():
        df.to_csv(OUT_DIR / f"{split}.csv", index=False)
    report["counts"] = {
        split: {"total": len(df), **df["class_name"].value_counts().sort_index().to_dict()}
        for split, df in frames.items()
    }
    (OUT_DIR / "classes.json").write_text(json.dumps(class_names, indent=2))
    (OUT_DIR / "prepare_report.json").write_text(json.dumps(report, indent=2))

    print("Classes (label -> name):")
    for i, name in enumerate(class_names):
        print(f"  {i:2d}  {name}")
    for split, df in frames.items():
        removed = len(report["removed_cross_split_duplicates"].get(split, []))
        print(f"{split:5s}: {len(df):6d} images  (removed {removed} cross-split duplicates)")
    print(f"Identical images with conflicting labels: {len(report['label_conflicts'])}")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
