"""Within-host analysis: can context tell wet-weather from dry-weather pathogens on the same host?

The image plays no role here. For the hosts that carry both kinds of pathogen
    grape  downy mildew, black rot (wet)  vs  powdery mildew (dry)
    apple  scab (wet)                     vs  powdery mildew (dry)
    rose   black spot (wet)               vs  powdery mildew (dry)
we pool the three hosts into one binary task, "wet-weather pathogen?", with the host as a
one-hot feature, and compare context feature sets with L2 logistic regression (standardised
features; C chosen on val). Reported on test: ROC-AUC and balanced accuracy, with paired
bootstrap CIs against the location + season model.

Also writes descriptive statistics (median per class, Mann-Whitney U p-value and rank-biserial
effect size for wet vs dry within each host) for key weather variables.

Outputs: runs/analysis/host_groups_models.csv, runs/analysis/host_groups_descriptive.csv

Usage (from the repository root):
    python analysis/host_groups.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.context import ContextFeatures  # noqa: E402

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
OUT = PAVAN_DIR / "runs" / "analysis"
HOSTS = {
    "grape": {"wet": ["grape_downy_mildew", "grape_black_rot"], "dry": ["grape_powdery_mildew"]},
    "apple": {"wet": ["apple_scab"], "dry": ["apple_powdery_mildew"]},
    "rose": {"wet": ["rose_black_spot"], "dry": ["rose_powdery_mildew"]},
}
FEATURE_SETS = {
    "host_only": (),
    "where_when": ("where", "when"),
    "weather": ("weather",),
    "knowledge": ("knowledge",),
    "anomaly": ("anomaly",),
    "rain_wetness_14d": "rain_wetness",
    "where_when+weather": ("where", "when", "weather"),
    "where_when+knowledge": ("where", "when", "knowledge"),
    "where_when+anomaly": ("where", "when", "anomaly"),
    "where_when+all_weather": ("where", "when", "weather", "knowledge", "anomaly"),
}
DESCRIPTIVE = ["precip_14d", "rain_days_14d", "wet_hours_14d", "longest_wet_spell_14d", "vpd_mean_14d",
               "rh_mean_14d", "t_mean_14d"]


def features(ctx: ContextFeatures, ids, spec, hosts: np.ndarray) -> np.ndarray:
    host_onehot = np.stack([hosts == h for h in HOSTS], 1).astype(np.float32)
    if spec == "rain_wetness":
        x = ctx.summary.loc[ids, ["precip_14d", "wet_hours_14d"]].to_numpy(dtype=np.float32)
    elif spec:
        x = ctx.build(ids, spec)
    else:
        return host_onehot
    return np.concatenate([host_onehot, x], 1)


def fit_logreg(x_tr, y_tr, x_va, y_va):
    """Undefined features (e.g. temperature during wet hours when there were none) are
    imputed with the training median inside the returned scaler pipeline."""
    imputer = SimpleImputer(strategy="median").fit(x_tr)
    scaler = make_pipeline(imputer, StandardScaler()).fit(x_tr)
    best = None
    for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        m = LogisticRegression(C=c, max_iter=5000).fit(scaler.transform(x_tr), y_tr)
        auc = roc_auc_score(y_va, m.predict_proba(scaler.transform(x_va))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, m)
    return scaler, best[1]


def bootstrap_auc_diff(y, p_a, p_b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = ContextFeatures()
    obs = ctx.obs
    class_to = {}
    for host, parts in HOSTS.items():
        for kind, classes in parts.items():
            for c in classes:
                class_to[c] = (host, int(kind == "wet"))
    sel = obs[obs["class_key"].isin(class_to)]
    splits = pd.read_csv(INAT_DIR / "splits.csv").set_index("gbif_id")

    # Descriptive statistics (all selected observations).
    desc_rows = []
    for host, parts in HOSTS.items():
        wet_ids = sel.index[sel["class_key"].isin(parts["wet"])]
        dry_ids = sel.index[sel["class_key"].isin(parts["dry"])]
        for var in DESCRIPTIVE:
            a, b = ctx.summary.loc[wet_ids, var].dropna(), ctx.summary.loc[dry_ids, var].dropna()
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            desc_rows.append({"host": host, "variable": var, "n_wet": len(a), "n_dry": len(b),
                              "median_wet": float(a.median()), "median_dry": float(b.median()),
                              "rank_biserial": float(2 * u / (len(a) * len(b)) - 1), "p_value": float(p)})
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(OUT / "host_groups_descriptive.csv", index=False)

    rows = []
    for setting in ("random", "temporal", "spatial"):
        split = splits[f"split_{setting}"]
        ids = {s: [i for i in sel.index if split.get(i) == s] for s in ("train", "val", "test")}
        y = {s: np.array([class_to[obs.loc[i, "class_key"]][1] for i in ids[s]]) for s in ids}
        hosts = {s: np.array([class_to[obs.loc[i, "class_key"]][0] for i in ids[s]]) for s in ids}
        probs = {}
        for name, spec in FEATURE_SETS.items():
            x = {s: features(ctx, ids[s], spec, hosts[s]) for s in ids}
            scaler, model = fit_logreg(x["train"], y["train"], x["val"], y["val"])
            p = model.predict_proba(scaler.transform(x["test"]))[:, 1]
            probs[name] = p
            rows.append({"setting": setting, "features": name, "n_train": len(y["train"]), "n_test": len(y["test"]),
                         "test_auc": roc_auc_score(y["test"], p),
                         "test_balanced_acc": balanced_accuracy_score(y["test"], p > 0.5)})
        for r in rows:
            if r["setting"] == setting and r["features"] != "where_when":
                lo, hi = bootstrap_auc_diff(y["test"], probs[r["features"]], probs["where_when"])
                r["auc_minus_where_when_ci95"] = f"[{lo:+.3f}, {hi:+.3f}]"
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "host_groups_models.csv", index=False)

    pd.set_option("display.width", 220)
    print("Descriptive (wet vs dry pathogens on the same host; rank-biserial > 0 = higher for wet):")
    view = desc[desc.variable.isin(["precip_14d", "wet_hours_14d", "vpd_mean_14d", "rain_days_14d"])]
    print(view.round(4).to_string(index=False))
    print("\nWet-vs-dry within host, context only (logistic regression), test set:")
    print(res.pivot_table(index="features", columns="setting", values="test_auc").round(3).to_string())
    print(res[["setting", "features", "auc_minus_where_when_ci95"]].dropna()
          .pivot_table(index="features", columns="setting", values="auc_minus_where_when_ci95", aggfunc="first").to_string())
    print("n_train/n_test:", res.groupby("setting")[["n_train", "n_test"]].first().to_dict("index"))


if __name__ == "__main__":
    main()
