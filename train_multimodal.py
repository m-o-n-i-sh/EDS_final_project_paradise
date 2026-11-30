"""Train the end-to-end image + context model (lib/multimodal.py) on the iNaturalist dataset.

The image backbone is initialised from the stage-1 image-only run of the same setting and
seed (runs/inat_image_<setting>_seed<seed>/best.pt), so differences come from the context
branches and fusion, not from a different starting point.

Outputs in runs/mm_<setting>_<branches>_<fusion>_seed<seed>/:
    best.pt, history.jsonl, metrics.json (test metrics, host-group metrics, test-time branch
    ablations, gate statistics), test_outputs.npz (gbif_id, logits, labels, gates)

Usage (from the repository root):
    python train_multimodal.py --setting random --branches weather,knowledge,where_when --fusion gated --seed 0
    python train_multimodal.py --setting random --branches none        # image-only control, same recipe
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fusion import group_metrics
from lib.context import ContextFeatures
from lib.data import build_transform
from lib.metrics import compute_metrics
from lib.multimodal import (CONTEXT_BRANCHES, RELIABILITY_NAMES, INatMultimodalDataset, MultimodalNet,
                            Standardizer, load_stage1_backbone, save_json)
from train import PAVAN_DIR, seed_everything, warmup_cosine

INAT_DIR = PAVAN_DIR / "data" / "inat"


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, device, amp: bool, drop: tuple[str, ...] = ()):
    model.eval()
    logits, labels, ids, gates = [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out, g = model(batch, drop=drop)
        logits.append(out.float().cpu())
        labels.append(batch["label"].cpu())
        ids.append(batch["gbif_id"].cpu())
        if g is not None:
            gates.append(g.float().cpu())
    gates = torch.cat(gates).numpy() if gates else None
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(ids).numpy(), gates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", required=True, choices=["random", "temporal", "spatial"])
    parser.add_argument("--branches", default="weather,knowledge,where_when", help="comma list or 'none'")
    parser.add_argument("--fusion", default="gated", choices=["concat", "gated"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--lr-heads", type=float, default=1e-3)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--init-from", default=None,
                        help="stage-1 checkpoint (default: matching image run); 'none' = ImageNet weights")
    parser.add_argument("--photos-csv", default=str(INAT_DIR / "photos.csv"))
    parser.add_argument("--limit", type=int, default=None, help="cap observations per split (smoke tests)")
    parser.add_argument("--backbone", default="tf_efficientnetv2_s.in21k_ft_in1k")
    args = parser.parse_args()

    branches = () if args.branches == "none" else tuple(b for b in args.branches.split(",") if b)
    assert set(branches) <= set(CONTEXT_BRANCHES), branches
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    tag = "+".join(branches) if branches else "image_only"
    run_dir = PAVAN_DIR / "runs" / f"mm_{args.setting}_{tag}_{args.fusion}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "args.json", vars(args))

    class_names = list(json.loads((INAT_DIR / "classes.json").read_text()))
    ctx = ContextFeatures()
    photos = pd.read_csv(args.photos_csv)
    split = pd.read_csv(INAT_DIR / "splits.csv").set_index("gbif_id")[f"split_{args.setting}"]
    ok = ctx.available() & set(photos.loc[photos["photo_index"] == 0, "gbif_id"])
    ids = {s: sorted(i for i in split.index[split == s] if i in ok) for s in ("train", "val", "test")}
    if args.limit:
        ids = {s: v[: args.limit] for s, v in ids.items()}

    standardizers = {
        "weather": Standardizer(np.stack(ctx.daily.loc[ids["train"]].to_list())),
        "knowledge": Standardizer(ctx.knowledge(ids["train"])),
        "where_when": Standardizer(ctx.build(ids["train"], ("where", "when"))),
    }
    datasets = {s: INatMultimodalDataset(ids[s], ctx, photos, INAT_DIR, build_transform(args.image_size, s == "train"),
                                         s == "train", standardizers) for s in ids}
    loaders = {s: DataLoader(d, batch_size=args.batch_size, shuffle=s == "train", drop_last=s == "train",
                             num_workers=args.workers, pin_memory=amp, persistent_workers=args.workers > 0)
               for s, d in datasets.items()}
    print(f"[{args.setting}] branches={tag} fusion={args.fusion} | " + ", ".join(f"{s} {len(v)}" for s, v in ids.items()))

    model = MultimodalNet(
        len(class_names), args.backbone, branches, args.fusion,
        weather_dim=datasets["train"].weather.shape[-1], knowledge_dim=datasets["train"].knowledge.shape[-1],
        where_when_dim=datasets["train"].where_when.shape[-1], modality_dropout=args.modality_dropout,
        pretrained=args.init_from == "none",
    )
    if args.init_from != "none":
        init = Path(args.init_from) if args.init_from else PAVAN_DIR / "runs" / f"inat_image_{args.setting}_seed{args.seed}" / "best.pt"
        load_stage1_backbone(model, init)
    model.to(device)

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr_backbone},
                                   {"params": head_params, "lr": args.lr_heads}], weight_decay=0.05)
    steps = len(loaders["train"])
    scheduler = warmup_cosine(optimizer, steps, args.epochs * steps)
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    history = run_dir / "history.jsonl"
    history.write_text("")
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        loss_sum = seen = 0
        for batch in loaders["train"]:
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out, _ = model(batch)
                loss = criterion(out, batch["label"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(batch["label"])
            seen += len(batch["label"])
        logits, labels, _, _ = predict(model, loaders["val"], device, amp)
        val = compute_metrics(logits, labels, class_names)
        is_best = val["f1_macro"] > best_f1
        if is_best:
            best_f1 = val["f1_macro"]
            torch.save({"model": model.state_dict(), "args": vars(args), "class_names": class_names,
                        "standardizers": {k: v.state() for k, v in standardizers.items()}}, run_dir / "best.pt")
        rec = {"epoch": epoch, "train_loss": loss_sum / seen, "val_acc": val["accuracy"], "val_f1": val["f1_macro"],
               "val_nll": val["nll"], "seconds": round(time.time() - start, 1)}
        with history.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch:2d} | loss {rec['train_loss']:.4f} | val acc {val['accuracy']:.4f} f1 {val['f1_macro']:.4f} "
              f"nll {val['nll']:.4f} | {rec['seconds']}s{'  *best' if is_best else ''}", flush=True)

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])
    logits, labels, gids, gates = predict(model, loaders["test"], device, amp)
    test = compute_metrics(logits, labels, class_names)
    results = {"test": {k: test[k] for k in ("num_samples", "accuracy", "f1_macro", "nll", "ece", "brier")},
               "host_groups": group_metrics(logits, labels, class_names), "per_class": test["per_class"]}
    # How much does the trained model rely on each context branch? Zero it at test time.
    results["test_time_ablation"] = {}
    for name in branches:
        l_drop, _, _, _ = predict(model, loaders["test"], device, amp, drop=(name,))
        m = compute_metrics(l_drop, labels, class_names)
        results["test_time_ablation"][f"without_{name}"] = {"accuracy": m["accuracy"], "nll": m["nll"]}
    if gates is not None:
        rel = np.stack([datasets["test"][i]["reliability"].numpy() for i in range(len(datasets["test"]))])
        results["gates"] = {
            name: {"mean": float(gates[:, k].mean()), "std": float(gates[:, k].std()),
                   "corr_with_reliability": {r: float(np.corrcoef(gates[:, k], rel[:, j])[0, 1])
                                             for j, r in enumerate(RELIABILITY_NAMES) if rel[:, j].std() > 0}}
            for k, name in enumerate(branches)
        }
    save_json(run_dir / "metrics.json", results)
    np.savez_compressed(run_dir / "test_outputs.npz", gbif_id=gids, logits=logits, labels=labels,
                        gates=gates if gates is not None else np.zeros((0,)))
    print(f"\nTEST acc {test['accuracy']:.4f} f1 {test['f1_macro']:.4f} nll {test['nll']:.4f} ece {test['ece']:.4f}")
    print("host groups:", {k: round(v, 3) for k, v in results["host_groups"].items() if k.endswith("_acc")})
    print("test-time ablation:", results["test_time_ablation"])


if __name__ == "__main__":
    main()
