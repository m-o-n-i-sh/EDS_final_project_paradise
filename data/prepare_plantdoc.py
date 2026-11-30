"""Map PlantDoc (field photos) onto our 15 PlantVillage classes and build leakage-free splits.

PlantDoc is used only as a *shifted evaluation domain* (plus a small pool of
labelled field images for recalibration experiments), never for training.

Sources (cloned into data/external/, CC-BY-4.0):
  PlantDoc-Dataset                   whole field photos, one label per image
  PlantDoc-Object-Detection-Dataset  same kind of photos with per-leaf boxes (VOC XML);
                                     leaves are cropped out so inputs resemble PlantVillage's
                                     single-leaf images

Steps:
  1. Map each PlantDoc class to a PlantVillage label, or mark it out-of-label-space
     (crops/diseases our model never saw -> used for unknown-class rejection).
  2. Perceptual-hash (dHash) every image, confirm candidates pixel-wise; group near-duplicates (PlantDoc's own
     train/test folders are known to overlap) so no group spans two of our splits.
  3. Flag/drop PlantDoc images that are near-duplicates of a PlantVillage image.
  4. Re-split by group: 50% "cal" (recalibration pool) / 50% "test", stratified per class.

Outputs (data/splits/):
  plantdoc_cls.csv    whole-image set
  plantdoc_leaf.csv   cropped-leaf set (if the detection dataset is present)
  plantdoc_report.json

Usage (from the repository root):
    python data/prepare_plantdoc.py
"""

from __future__ import annotations

import hashlib
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PAVAN_DIR = Path(__file__).resolve().parents[1]
EXTERNAL = PAVAN_DIR / "data" / "external"
CLS_DIR = EXTERNAL / "PlantDoc-Dataset"
DET_DIR = EXTERNAL / "PlantDoc-Object-Detection-Dataset"
CROP_DIR = EXTERNAL / "plantdoc_leaf_crops"
SPLITS = PAVAN_DIR / "data" / "splits"
PV_IMAGE_ROOT = PAVAN_DIR / "data" / "legacy_plantvillage"

NEAR_DUP_BITS = 10         # dHash Hamming distance that makes a pair a duplicate *candidate*
MIN_THUMB_CORR = 0.95      # candidates must also match pixel-wise (32x32 grayscale correlation)
MIN_CROP_SIDE = 48         # ignore tiny leaf boxes
SEED = 0

# PlantDoc class -> PlantVillage class name (None = outside our label space).
PLANTDOC_TO_PV = {
    "Bell_pepper leaf spot": "Pepper__bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper__bell___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Potato leaf": "Potato___healthy",
    "Tomato leaf bacterial spot": "Tomato_Bacterial_spot",
    "Tomato Early blight leaf": "Tomato_Early_blight",
    "Tomato leaf late blight": "Tomato_Late_blight",
    "Tomato mold leaf": "Tomato_Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato_Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato leaf yellow virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato leaf mosaic virus": "Tomato__Tomato_mosaic_virus",
    "Tomato leaf": "Tomato_healthy",
    # Out of label space (other crops) -- kept for unknown-class rejection experiments.
    "Apple leaf": None, "Apple rust leaf": None, "Apple Scab Leaf": None,
    "Blueberry leaf": None, "Cherry leaf": None, "Corn Gray leaf spot": None,
    "Corn leaf blight": None, "Corn rust leaf": None, "grape leaf": None,
    "grape leaf black rot": None, "Peach leaf": None, "Raspberry leaf": None,
    "Soyabean leaf": None, "Soyabean leaf ": None, "Squash Powdery mildew leaf": None,
    "Strawberry leaf": None,
}


def dhash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def thumbnail(img: Image.Image) -> np.ndarray:
    """Z-normalised 32x32 grayscale vector; dot product / 1024 = Pearson correlation."""
    t = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).flatten()
    return (t - t.mean()) / (t.std() + 1e-6)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a[:, None], b[None, :])
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def group_near_duplicates(hashes: np.ndarray, thumbs: np.ndarray, md5s: list[str]) -> np.ndarray:
    """Union-find over exact (md5) and near duplicates (dHash candidate + thumbnail correlation)."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    by_md5 = {}
    for i, h in enumerate(md5s):
        if h in by_md5:
            union(i, by_md5[h])
        by_md5.setdefault(h, i)
    for start in range(0, len(hashes), 1024):
        d = hamming_matrix(hashes[start:start + 1024], hashes)
        for i, j in zip(*np.nonzero(d <= NEAR_DUP_BITS)):
            if start + i < j and thumbs[start + i] @ thumbs[j] / thumbs.shape[1] >= MIN_THUMB_CORR:
                union(start + i, j)
    return np.array([find(i) for i in range(len(hashes))])


def load_image(path: Path) -> Image.Image | None:
    try:
        img = Image.open(path)
        img.load()
        return img.convert("RGB")
    except Exception:
        return None


def collect_classification() -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    for orig_split in ("train", "test"):
        for class_dir in sorted((CLS_DIR / orig_split).iterdir()):
            for f in sorted(class_dir.iterdir()):
                img = load_image(f)
                if img is None:
                    bad.append(str(f.relative_to(EXTERNAL)))
                    continue
                rows.append({
                    "image_path": str(f.relative_to(EXTERNAL)),
                    "plantdoc_class": class_dir.name,
                    "orig_split": orig_split,
                    "parent_image": str(f.relative_to(EXTERNAL)),
                    "md5": hashlib.md5(f.read_bytes()).hexdigest(),
                    "dhash": dhash(img),
                    "thumb": thumbnail(img),
                })
    return rows, bad


def collect_leaf_crops() -> tuple[list[dict], list[str]]:
    """Crop every annotated leaf box from the detection dataset's VOC XML files."""
    rows, bad = [], []
    for xml_path in sorted(DET_DIR.rglob("*.xml")):
        img_path = next((p for p in xml_path.parent.glob(xml_path.stem + ".*") if p.suffix.lower() != ".xml"), None)
        img = load_image(img_path) if img_path else None
        if img is None:
            bad.append(str(xml_path.relative_to(EXTERNAL)))
            continue
        orig_split = "test" if "test" in str(xml_path.relative_to(DET_DIR)).lower() else "train"
        parent_md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
        for k, obj in enumerate(ET.parse(xml_path).getroot().iter("object")):
            box = obj.find("bndbox")
            x0, y0, x1, y1 = (int(float(box.find(t).text)) for t in ("xmin", "ymin", "xmax", "ymax"))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(img.width, x1), min(img.height, y1)
            if min(x1 - x0, y1 - y0) < MIN_CROP_SIDE:
                continue
            crop = img.crop((x0, y0, x1, y1))
            out = CROP_DIR / orig_split / f"{parent_md5[:12]}_{k}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            crop.save(out, quality=95)
            rows.append({
                "image_path": str(out.relative_to(EXTERNAL)),
                "plantdoc_class": obj.find("name").text.strip(),
                "orig_split": orig_split,
                "parent_image": str(img_path.relative_to(EXTERNAL)),
                "md5": parent_md5,          # grouping is by parent photo, not by crop
                "dhash": dhash(crop),
                "thumb": thumbnail(crop),
            })
    return rows, bad


def plantvillage_fingerprints() -> tuple[np.ndarray, np.ndarray]:
    paths = []
    for split in ("train", "val", "test"):
        paths += pd.read_csv(SPLITS / f"{split}.csv")["image_path"].tolist()
    hashes, thumbs = [], []
    for p in paths:
        with Image.open(PV_IMAGE_ROOT / p) as img:
            hashes.append(dhash(img))
            thumbs.append(thumbnail(img))
    return np.array(hashes, dtype=np.uint64), np.stack(thumbs)


def finalize(rows: list[dict], name: str, pv: tuple[np.ndarray, np.ndarray], class_names: list[str], report: dict) -> None:
    df = pd.DataFrame(rows)
    unknown = sorted(set(df["plantdoc_class"]) - set(PLANTDOC_TO_PV))
    if unknown:
        raise KeyError(f"{name}: unmapped PlantDoc classes {unknown}")
    df["class_name"] = df["plantdoc_class"].map(PLANTDOC_TO_PV).fillna("")
    df["label"] = df["class_name"].map({c: i for i, c in enumerate(class_names)}).fillna(-1).astype(int)

    hashes = df["dhash"].to_numpy(dtype=np.uint64)
    thumbs = np.stack(df.pop("thumb").to_list())
    df["group_id"] = group_near_duplicates(hashes, thumbs, df["md5"].tolist())

    # Near-duplicates of PlantVillage images would leak the training domain into the "field" test.
    pv_hashes, pv_thumbs = pv
    pv_dup = np.zeros(len(df), dtype=bool)
    for start in range(0, len(hashes), 512):
        d = hamming_matrix(hashes[start:start + 512], pv_hashes)
        for i, j in zip(*np.nonzero(d <= NEAR_DUP_BITS)):
            if thumbs[start + i] @ pv_thumbs[j] / thumbs.shape[1] >= MIN_THUMB_CORR:
                pv_dup[start + i] = True
    dropped_pv = df.loc[pv_dup, "image_path"].tolist()
    df = df.loc[~pv_dup].reset_index(drop=True)

    # A group whose members carry different PlantDoc labels is ambiguous: drop it.
    conflicting = df.groupby("group_id")["plantdoc_class"].nunique()
    conflicting = conflicting[conflicting > 1].index
    dropped_conflict = df.loc[df["group_id"].isin(conflicting), "image_path"].tolist()
    df = df.loc[~df["group_id"].isin(conflicting)].reset_index(drop=True)

    # Group-aware 50/50 split per PlantDoc class.
    rng = random.Random(SEED)
    split_of_group = {}
    for _, g in df.groupby("plantdoc_class"):
        groups = sorted(g["group_id"].unique())
        rng.shuffle(groups)
        for i, gid in enumerate(groups):
            split_of_group[gid] = "cal" if i % 2 == 0 else "test"
    df["split"] = df["group_id"].map(split_of_group)
    df["dhash"] = df["dhash"].map(lambda h: f"{int(h):016x}")

    cols = ["image_path", "label", "class_name", "plantdoc_class", "split", "group_id",
            "parent_image", "orig_split", "md5", "dhash"]
    df[cols].to_csv(SPLITS / f"plantdoc_{name}.csv", index=False)

    dup_groups = df.groupby("group_id").size()
    report[name] = {
        "images": len(df),
        "in_label_space": int((df["label"] >= 0).sum()),
        "out_of_label_space": int((df["label"] < 0).sum()),
        "near_duplicate_groups_size_gt1": int((dup_groups > 1).sum()),
        "images_in_duplicate_groups": int(dup_groups[dup_groups > 1].sum()),
        "dropped_plantvillage_near_duplicates": dropped_pv,
        "dropped_label_conflict_groups": dropped_conflict,
        "per_class": {
            cls: {"label": int(g["label"].iloc[0]), "cal": int((g["split"] == "cal").sum()),
                  "test": int((g["split"] == "test").sum())}
            for cls, g in df.groupby("plantdoc_class")
        },
    }
    print(f"\n[{name}] {len(df)} images | in label space {report[name]['in_label_space']} | "
          f"out {report[name]['out_of_label_space']} | dropped: {len(dropped_pv)} PlantVillage near-dups, "
          f"{len(dropped_conflict)} label-conflict | {report[name]['images_in_duplicate_groups']} images in dup groups")
    for cls, c in sorted(report[name]["per_class"].items(), key=lambda kv: (kv[1]["label"] < 0, kv[1]["label"], kv[0])):
        target = class_names[c["label"]] if c["label"] >= 0 else "(out of label space)"
        print(f"  {cls:38s} -> {target:45s} cal {c['cal']:4d}  test {c['test']:4d}")


def main() -> None:
    class_names = json.loads((SPLITS / "classes.json").read_text())
    assert set(v for v in PLANTDOC_TO_PV.values() if v) <= set(class_names)

    print("Hashing PlantVillage images for leakage check...")
    pv = plantvillage_fingerprints()
    report = {"near_dup_bits": NEAR_DUP_BITS, "min_thumb_corr": MIN_THUMB_CORR, "seed": SEED}

    rows, bad = collect_classification()
    report["cls_unreadable"] = bad
    finalize(rows, "cls", pv, class_names, report)

    if any(DET_DIR.rglob("*.xml")):
        rows, bad = collect_leaf_crops()
        report["leaf_unreadable"] = bad
        finalize(rows, "leaf", pv, class_names, report)
    else:
        print("\nDetection dataset not found; skipping leaf crops.")

    (SPLITS / "plantdoc_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {SPLITS}/plantdoc_*.csv and plantdoc_report.json")


if __name__ == "__main__":
    main()
