"""Train an image-only leaf-disease classifier and save metrics + raw logits.

Outputs go to runs/<name>_seed<seed>/:
    config.yaml        resolved config for this run
    history.jsonl      one line of train/val metrics per epoch
    best.pt            weights with the best val macro-F1
    final_metrics.json val + test metrics of best.pt (per-class names are correct)
    {val,test}_logits.npz  raw logits and labels, for calibration / selective-prediction analysis

Usage (from the repository root):
    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --set seed=1 train.epochs=10
    python train.py --config configs/baseline.yaml --set data.limit=300 train.epochs=1 data.num_workers=0   # smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from lib.data import LeafDataset, build_transform
from lib.metrics import compute_metrics

PAVAN_DIR = Path(__file__).resolve().parent


def load_config(path: str, overrides: list[str]) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"Unknown config key: {key}")
        node[leaf] = yaml.safe_load(raw)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(cfg: dict) -> tuple[dict[str, DataLoader], list[str]]:
    data = cfg["data"]
    splits_dir = PAVAN_DIR / data["splits_dir"]
    image_root = PAVAN_DIR / data["image_root"]
    class_names = json.loads((splits_dir / "classes.json").read_text())
    loaders = {}
    for split in ("train", "val", "test"):
        train = split == "train"
        ds = LeafDataset(
            splits_dir / f"{split}.csv",
            image_root,
            build_transform(data["image_size"], train=train),
            limit=data["limit"],
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg["train"]["batch_size"],
            shuffle=train,
            drop_last=train,
            num_workers=data["num_workers"],
            pin_memory=torch.cuda.is_available(),
            persistent_workers=data["num_workers"] > 0,
        )
    return loaders, class_names


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(images.to(device, non_blocking=True))
        all_logits.append(logits.float().cpu())
        all_labels.append(labels)
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["train"]["amp"] and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    run_dir = PAVAN_DIR / "runs" / f"{cfg['name']}_seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    loaders, class_names = build_loaders(cfg)
    model = timm.create_model(
        cfg["model"]["backbone"],
        pretrained=cfg["model"]["pretrained"],
        num_classes=len(class_names),
        drop_rate=cfg["model"]["drop_rate"],
    ).to(device)

    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps_per_epoch = len(loaders["train"])
    scheduler = warmup_cosine(optimizer, tcfg["warmup_epochs"] * steps_per_epoch, tcfg["epochs"] * steps_per_epoch)
    criterion = nn.CrossEntropyLoss(label_smoothing=tcfg["label_smoothing"])

    print(f"device={device} amp={amp} run_dir={run_dir}")
    print(f"train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)} test={len(loaders['test'].dataset)}")

    best_f1, best_nll = -1.0, float("inf")
    history_path = run_dir / "history.jsonl"
    history_path.write_text("")
    for epoch in range(1, tcfg["epochs"] + 1):
        start = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels in loaders["train"]:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.size(0)

        val_logits, val_labels = predict(model, loaders["val"], device, amp)
        val = compute_metrics(val_logits, val_labels, class_names, cfg["eval"]["ece_bins"])
        is_best = val["f1_macro"] > best_f1 or (val["f1_macro"] == best_f1 and val["nll"] < best_nll)
        if is_best:
            best_f1, best_nll = val["f1_macro"], val["nll"]
            torch.save({"model": model.state_dict(), "config": cfg, "class_names": class_names, "epoch": epoch},
                       run_dir / "best.pt")

        record = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            **{f"val_{k}": val[k] for k in ("accuracy", "f1_macro", "nll", "ece")},
            "seconds": round(time.time() - start, 1),
        }
        with history_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"epoch {epoch:3d}/{tcfg['epochs']} | train_loss {record['train_loss']:.4f} acc {record['train_acc']:.4f} | "
            f"val acc {val['accuracy']:.4f} f1 {val['f1_macro']:.4f} nll {val['nll']:.4f} ece {val['ece']:.4f} | "
            f"{record['seconds']}s{'  *best' if is_best else ''}",
            flush=True,
        )

    # Final evaluation with the best checkpoint.
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])
    final = {}
    for split in ("val", "test"):
        logits, labels = predict(model, loaders[split], device, amp)
        np.savez_compressed(run_dir / f"{split}_logits.npz", logits=logits, labels=labels)
        final[split] = compute_metrics(logits, labels, class_names, cfg["eval"]["ece_bins"])
    (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2))

    test = final["test"]
    print(f"\nTEST  acc {test['accuracy']:.4f}  f1_macro {test['f1_macro']:.4f}  "
          f"nll {test['nll']:.4f}  ece {test['ece']:.4f}  brier {test['brier']:.4f}")
    worst = sorted(test["per_class"].items(), key=lambda kv: kv[1]["f1"])[:3]
    print("lowest per-class F1: " + ", ".join(f"{n} {m['f1']:.3f}" for n, m in worst))


if __name__ == "__main__":
    main()
