"""Image + context late fusion on the iNaturalist disease dataset (CPU only).

For one split setting:
  1. Train a context-only classifier p(y | context) for each combination of context
     groups (where / when / weather / knowledge) on the train split
     (HistGradientBoosting; context features from lib/context.py).
  2. For each image run (seed): temperature-scale the image logits on val, then fuse
         log p(y | image, context) = log p_T(y | image) + w * (log p(y | context) - log p(y))
     ("product of experts" with a class-prior correction). w is chosen on val NLL.
  3. Report test metrics per model and seed, paired-bootstrap confidence intervals for the
     key comparisons, and accuracy within host groups (grape / apple / rose), where
     wet-weather and dry-weather pathogens share a host.

Outputs: runs/fusion/<setting>/{results.csv, groups.csv, comparisons.json}

Usage (from the repository root):
    python fusion.py --setting random --runs runs/inat_image_random_seed*
    python fusion.py --setting random --context-only      # no image model needed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from lib.context import ContextFeatures
from lib.metrics import compute_metrics

PAVAN_DIR = Path(__file__).resolve().parent
INAT_DIR = PAVAN_DIR / "data" / "inat"

COMBOS = {
    "where_when": ("where", "when"),
    "weather": ("weather",),
    "knowledge": ("knowledge",),
    "weather_knowledge": ("weather", "knowledge"),
    "where_when_weather": ("where", "when", "weather"),
    "where_when_knowledge": ("where", "when", "knowledge"),
    "all": ("where", "when", "weather", "knowledge"),
    "anomaly": ("anomaly",),
    "where_when_anomaly": ("where", "when", "anomaly"),
    "all_plus_anomaly": ("where", "when", "weather", "knowledge", "anomaly"),
}
HOST_GROUPS = {
    "grape": ["grape_downy_mildew", "grape_powdery_mildew", "grape_black_rot"],
    # cedar-apple rust is excluded: its photos are almost all galls on juniper, not apple leaves.
    "apple": ["apple_scab", "apple_powdery_mildew"],
    "rose": ["rose_black_spot", "rose_powdery_mildew"],
}
# The comparison that answers the research question, plus supporting ones.
COMPARISONS = [
    ("image+where_when_anomaly", "image+where_when"),
    ("image+all_plus_anomaly", "image+where_when"),
    ("image+all", "image+where_when"),
    ("image+where_when_weather", "image+where_when"),
    ("image+where_when_knowledge", "image+where_when"),
    ("image+where_when", "image"),
    ("image+all", "image"),
]


def fit_context_model(x_train, y_train, x_val, y_val, seed: int) -> HistGradientBoostingClassifier:
    """Early-stopped on our observer-grouped val split (not a random internal holdout)."""
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=True, n_iter_no_change=30, random_state=seed,
    )
    keep = np.isin(y_val, np.unique(y_train))   # val rows of classes unseen in train cannot be scored
    return model.fit(x_train, y_train, X_val=x_val[keep], y_val=y_val[keep])


def full_log_proba(model, x, num_classes: int) -> np.ndarray:
    """Log-probabilities over all classes (classes absent from training get ~0 probability)."""
    out = np.full((len(x), num_classes), np.log(1e-6))
    out[:, model.classes_] = np.log(np.clip(model.predict_proba(x), 1e-6, 1.0))
    return log_softmax(out, axis=1)


def nll(logp: np.ndarray, y: np.ndarray) -> float:
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda t: nll(log_softmax(logits / t, axis=1), y), bounds=(0.05, 20), method="bounded")
    return float(res.x)


def fuse(img_logp, ctx_logp, log_prior, w):
    return log_softmax(img_logp + w * (ctx_logp - log_prior), axis=1)


def best_weight(img_logp, ctx_logp, log_prior, y) -> float:
    grid = np.round(np.arange(0, 2.01, 0.05), 2)
    return float(min(grid, key=lambda w: nll(fuse(img_logp, ctx_logp, log_prior, w), y)))


def group_metrics(logp: np.ndarray, y: np.ndarray, class_names: list[str]) -> dict:
    pred = logp.argmax(1)
    out = {}
    for group, members in HOST_GROUPS.items():
        idx = [class_names.index(m) for m in members]
        mask = np.isin(y, idx)
        if mask.any():
            out[f"{group}_acc"] = float((pred[mask] == y[mask]).mean())
            out[f"{group}_within_group_confusion"] = float((np.isin(pred[mask], idx) & (pred[mask] != y[mask])).mean())
            out[f"{group}_n"] = int(mask.sum())
    return out


def paired_bootstrap(logp_a, logp_b, y, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    correct_a, correct_b = logp_a.argmax(1) == y, logp_b.argmax(1) == y
    nll_a, nll_b = -logp_a[np.arange(len(y)), y], -logp_b[np.arange(len(y)), y]
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    d_acc = correct_a[idx].mean(1) - correct_b[idx].mean(1)
    d_nll = nll_a[idx].mean(1) - nll_b[idx].mean(1)
    return {
        "delta_accuracy": float(correct_a.mean() - correct_b.mean()),
        "delta_accuracy_ci95": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
        "delta_nll": float(nll_a.mean() - nll_b.mean()),
        "delta_nll_ci95": [float(np.percentile(d_nll, 2.5)), float(np.percentile(d_nll, 97.5))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", required=True, choices=["random", "temporal", "spatial"])
    parser.add_argument("--runs", nargs="*", default=[], help="image run dirs with features_all.npz")
    parser.add_argument("--context-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    class_names = list(json.loads((INAT_DIR / "classes.json").read_text()))
    num_classes = len(class_names)
    ctx = ContextFeatures()
    splits = pd.read_csv(INAT_DIR / "splits.csv").set_index("gbif_id")[f"split_{args.setting}"]
    labels = pd.read_csv(INAT_DIR / "observations.csv").set_index("gbif_id")["label"]

    image_runs = {}
    if not args.context_only:
        for run in args.runs:
            z = np.load(PAVAN_DIR / run / "features_all.npz")
            image_runs[Path(run).name] = pd.DataFrame(z["logits"], index=z["gbif_id"])
    ids_ok = ctx.available()
    for logits in image_runs.values():
        ids_ok &= set(logits.index)
    ids = {s: sorted(i for i in splits.index[splits == s] if i in ids_ok) for s in ("train", "val", "test")}
    y = {s: labels.loc[ids[s]].to_numpy() for s in ids}
    print(f"[{args.setting}] observations with all inputs: " + ", ".join(f"{s} {len(v)}" for s, v in ids.items()))

    prior = np.bincount(y["train"], minlength=num_classes) + 1.0
    log_prior = np.log(prior / prior.sum())

    rows, group_rows, logps = [], [], {}

    def record(name: str, seed, logp_test: np.ndarray, extra: dict | None = None):
        m = compute_metrics(logp_test, y["test"], class_names)
        g = group_metrics(logp_test, y["test"], class_names)
        rows.append({"model": name, "seed": seed, **{k: m[k] for k in ("accuracy", "f1_macro", "nll", "ece", "brier")}, **(extra or {})})
        group_rows.append({"model": name, "seed": seed, **g})
        logps.setdefault(name, []).append(logp_test)

    ctx_logp = {}
    for combo, groups in COMBOS.items():
        model = fit_context_model(ctx.build(ids["train"], groups), y["train"],
                                  ctx.build(ids["val"], groups), y["val"], args.seed)
        ctx_logp[combo] = {s: full_log_proba(model, ctx.build(ids[s], groups), num_classes) for s in ("val", "test")}
        record(f"context:{combo}", "-", ctx_logp[combo]["test"])

    for run_name, logits_df in image_runs.items():
        logits = {s: logits_df.loc[ids[s]].to_numpy() for s in ("val", "test")}
        temp = fit_temperature(logits["val"], y["val"])
        img = {s: log_softmax(logits[s] / temp, axis=1) for s in logits}
        record("image", run_name, img["test"], {"temperature": temp})
        for combo in COMBOS:
            w = best_weight(img["val"], ctx_logp[combo]["val"], log_prior, y["val"])
            record(f"image+{combo}", run_name, fuse(img["test"], ctx_logp[combo]["test"], log_prior, w),
                   {"temperature": temp, "context_weight": w})

    out_dir = PAVAN_DIR / "runs" / "fusion" / args.setting
    out_dir.mkdir(parents=True, exist_ok=True)
    results, groups_df = pd.DataFrame(rows), pd.DataFrame(group_rows)
    results.to_csv(out_dir / "results.csv", index=False)
    groups_df.to_csv(out_dir / "groups.csv", index=False)

    comparisons = {}
    for a, b in COMPARISONS:
        if a in logps and b in logps:
            # Seed-averaged log-probabilities, then a paired bootstrap over test observations.
            mean_a = log_softmax(np.mean(logps[a], 0), axis=1)
            mean_b = log_softmax(np.mean(logps[b], 0), axis=1)
            comparisons[f"{a} vs {b}"] = paired_bootstrap(mean_a, mean_b, y["test"])
    (out_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2))

    # Does context matter more when the image model is unsure? Bin test observations by the
    # (seed-averaged) image confidence and compare models within each bin.
    if "image" in logps:
        seed_avg = {name: log_softmax(np.mean(v, 0), axis=1) for name, v in logps.items()}
        np.savez_compressed(out_dir / "test_logps.npz", gbif_id=np.array(ids["test"]), label=y["test"],
                            **{k.replace(":", "__").replace("+", "_plus_"): v for k, v in seed_avg.items()})
        conf = np.exp(seed_avg["image"].max(1))
        bins = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
        key_models = [m for m in ("image", "image+where_when", "image+weather", "image+where_when_weather",
                                  "image+where_when_knowledge", "image+where_when_anomaly", "image+all",
                                  "image+all_plus_anomaly") if m in seed_avg]
        conf_rows = []
        for lo, hi in bins:
            mask = (conf >= lo) & (conf < hi)
            row = {"image_confidence": f"[{lo:.2f}, {min(hi, 1):.2f})", "n": int(mask.sum())}
            for m in key_models:
                row[m] = float((seed_avg[m][mask].argmax(1) == y["test"][mask]).mean()) if mask.any() else np.nan
            conf_rows.append(row)
        by_conf = pd.DataFrame(conf_rows)
        by_conf.to_csv(out_dir / "by_image_confidence.csv", index=False)
        print("\naccuracy by image-model confidence (seed-averaged):")
        print(by_conf.round(3).to_string(index=False))

    metric_cols = ["accuracy", "f1_macro", "nll", "ece"]
    summary = results.groupby("model", sort=False)[metric_cols].agg(["mean", "std"]).round(4)
    print("\n" + summary.to_string())
    group_cols = [c for c in groups_df.columns if c.endswith("_acc")]
    print("\nwithin-host-group accuracy (mean over seeds):")
    print(groups_df.groupby("model", sort=False)[group_cols].mean().round(3).to_string())
    for name, c in comparisons.items():
        lo, hi = c["delta_accuracy_ci95"]
        print(f"{name:55s} Δacc {c['delta_accuracy']:+.4f} [{lo:+.4f}, {hi:+.4f}]  Δnll {c['delta_nll']:+.4f}")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
