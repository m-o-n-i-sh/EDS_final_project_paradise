"""Evaluate trained runs on any split CSV (e.g. PlantDoc) and save logits for later analysis.

For each run directory, writes:
    eval_<name>.npz    logits for every row of the CSV (+ labels, -1 = outside our label space)
    eval_<name>.json   metrics on in-label-space rows (all / per split column if present),
                       plus confidence on out-of-label-space rows

Usage (from the repository root):
    python evaluate.py --runs runs/effnetv2s_baseline_seed* \\
        --csv data/splits/plantdoc_cls.csv --image-root data/external --name plantdoc_cls
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

from lib.data import LeafDataset, build_transform
from lib.metrics import compute_metrics
from train import PAVAN_DIR, predict


def evaluate_run(run_dir: Path, csv: Path, image_root: Path, name: str, batch_size: int, workers: int) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    cfg, class_names = ckpt["config"], ckpt["class_names"]
    model = timm.create_model(cfg["model"]["backbone"], pretrained=False, num_classes=len(class_names))
    model.load_state_dict(ckpt["model"])
    model.to(device)

    ds = LeafDataset(csv, image_root, build_transform(cfg["data"]["image_size"], train=False))
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda")
    amp = cfg["train"]["amp"] and device.type == "cuda"
    logits, labels = predict(model, loader, device, amp)
    np.savez_compressed(run_dir / f"eval_{name}.npz", logits=logits, labels=labels)

    df = ds.df
    known = labels >= 0
    results = {"csv": str(csv), "all": compute_metrics(logits[known], labels[known], class_names)}
    if "split" in df.columns:
        for split in sorted(df["split"].unique()):
            mask = known & (df["split"] == split).to_numpy()
            results[split] = compute_metrics(logits[mask], labels[mask], class_names)
    if (~known).any():
        msp = softmax(logits, axis=1).max(axis=1)
        results["out_of_label_space"] = {
            "num_samples": int((~known).sum()),
            "mean_confidence": float(msp[~known].mean()),
            "mean_confidence_in_label_space": float(msp[known].mean()),
        }
    (run_dir / f"eval_{name}.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories containing best.pt")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--name", required=True, help="tag used in output filenames")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    summary = []
    for run in args.runs:
        run_dir = Path(run).resolve()
        r = evaluate_run(run_dir, PAVAN_DIR / args.csv, PAVAN_DIR / args.image_root, args.name,
                         args.batch_size, args.workers)
        a = r["all"]
        ood = r.get("out_of_label_space", {})
        summary.append({"run": run_dir.name, "n": a["num_samples"], "accuracy": a["accuracy"],
                        "f1_macro": a["f1_macro"], "ece": a["ece"], "nll": a["nll"],
                        "mean_conf": a["mean_confidence"], "ood_mean_conf": ood.get("mean_confidence")})
        print(f"{run_dir.name}: acc {a['accuracy']:.4f} f1 {a['f1_macro']:.4f} ece {a['ece']:.4f} "
              f"conf {a['mean_confidence']:.4f} | out-of-space conf {ood.get('mean_confidence', float('nan')):.4f}",
              flush=True)
    df = pd.DataFrame(summary)
    print("\nmean ± std over runs:")
    for col in ("accuracy", "f1_macro", "ece", "nll", "mean_conf", "ood_mean_conf"):
        if df[col].notna().all():
            print(f"  {col:14s} {df[col].mean():.4f} ± {df[col].std(ddof=1) if len(df) > 1 else 0:.4f}")


if __name__ == "__main__":
    main()
