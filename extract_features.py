"""Save image-model logits + pooled embeddings for the first photo of every iNat observation.

Writes <run>/features_all.npz with gbif_id, label, logits (N, C) and embedding (N, D, float16),
covering observations in every split, so fusion models (fusion.py) can be trained and
evaluated on CPU without touching the image backbone again.

With --corruption/--severity, only val + test photos are processed, degraded with
lib/corruptions.py, and saved as <run>/features_<corruption>_s<severity>.npz together with the
measured quality (sharpness, exposure, contrast) of each degraded photo.

Usage (from the repository root):
    python extract_features.py --run runs/inat_image_random_seed0 --setting random
    python extract_features.py --run runs/inat_image_random_seed0 --setting random --corruption blur --severity 2
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader

from lib.corruptions import CORRUPTIONS, corrupt
from lib.data import LeafDataset, build_transform
from lib.multimodal import image_quality
from train import PAVAN_DIR


class CorruptedLeafDataset(LeafDataset):
    def __init__(self, *a, corruption: str, severity: int, **kw):
        super().__init__(*a, **kw)
        self.corruption, self.severity = corruption, severity

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(self.image_root / row["image_path"]) as img:
            rgb = corrupt(np.array(img.convert("RGB")), self.corruption, self.severity, seed=int(row["gbif_id"]) % 2**32)
        quality = torch.tensor(image_quality(rgb), dtype=torch.float32)
        return self.transform(image=rgb)["image"], torch.tensor(int(row["label"])), quality


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--setting", required=True, choices=["random", "temporal", "spatial"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--corruption", default="none", choices=["none", *CORRUPTIONS])
    parser.add_argument("--severity", type=int, default=1, choices=[1, 2, 3])
    args = parser.parse_args()
    corrupted = args.corruption != "none"

    run_dir = PAVAN_DIR / args.run
    split_dir = PAVAN_DIR / "data" / "inat" / "image_splits" / args.setting
    rows = pd.concat([pd.read_csv(split_dir / f"{s}.csv") for s in ("train", "val", "test")])
    rows = rows[rows["photo_index"] == 0].drop_duplicates("gbif_id").reset_index(drop=True)
    # "unused" observations (temporal/spatial) are not in these CSVs; add them from the random setting.
    random_dir = PAVAN_DIR / "data" / "inat" / "image_splits" / "random"
    extra = pd.concat([pd.read_csv(random_dir / f"{s}.csv") for s in ("train", "val", "test")])
    extra = extra[(extra["photo_index"] == 0) & ~extra["gbif_id"].isin(rows["gbif_id"])]
    rows = pd.concat([rows, extra]).reset_index(drop=True)
    if corrupted:
        rows = pd.concat([pd.read_csv(split_dir / f"{s}.csv") for s in ("val", "test")])
        rows = rows[rows["photo_index"] == 0].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    cfg = ckpt["config"]
    model = timm.create_model(cfg["model"]["backbone"], pretrained=False, num_classes=len(ckpt["class_names"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tmp:
        rows.to_csv(tmp.name, index=False)
    transform = build_transform(cfg["data"]["image_size"], train=False)
    if corrupted:
        ds = CorruptedLeafDataset(tmp.name, PAVAN_DIR / cfg["data"]["image_root"], transform,
                                  corruption=args.corruption, severity=args.severity)
    else:
        ds = LeafDataset(tmp.name, PAVAN_DIR / cfg["data"]["image_root"], transform)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    amp = cfg["train"]["amp"] and device.type == "cuda"

    logits, embeddings, qualities = [], [], []
    for batch in loader:
        images = batch[0]
        if corrupted:
            qualities.append(batch[2].numpy())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            feats = model.forward_head(model.forward_features(images.to(device)), pre_logits=True)
            out = model.get_classifier()(feats)
        embeddings.append(feats.float().cpu().numpy().astype(np.float16))
        logits.append(out.float().cpu().numpy())
    out_name = f"features_{args.corruption}_s{args.severity}.npz" if corrupted else "features_all.npz"
    extra_arrays = {"quality": np.concatenate(qualities)} if corrupted else {}
    np.savez_compressed(run_dir / out_name, gbif_id=rows["gbif_id"].to_numpy(),
                        label=rows["label"].to_numpy(), logits=np.concatenate(logits),
                        embedding=np.concatenate(embeddings), **extra_arrays)
    Path(tmp.name).unlink()
    print(f"saved features for {len(rows)} observations to {run_dir / out_name}")


if __name__ == "__main__":
    main()
