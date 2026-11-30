"""Does context help more when the photo is bad?  Late fusion under photo degradation (CPU).

Uses the degraded val/test predictions from extract_features.py --corruption (lib/corruptions.py)
and the same context models as fusion.py. For every setting x corruption x severity x seed:

    image          image only (temperature from clean val)
    clean_tuned    image + context with temperature and context weight tuned on *clean* val,
                   applied unchanged to degraded photos (naive deployment)
    quality_gated  reliability-aware: per-photo context weight
                       w = w0 + w1 * (1 - sharpness) + w2 * (1 - exposure)
                   from the *measured* quality of that photo; (w0, w1, w2) fitted once on a
                   pooled val set (clean + all corruptions) -- no per-corruption tuning
    oracle         temperature and weight re-tuned on degraded val of that exact condition

Outputs: runs/fusion_corrupt/<setting>.csv and a printed summary.

Usage (from the repository root):
    python fusion_corrupt.py --setting random --context all
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

from fusion import COMBOS, best_weight, fit_context_model, fit_temperature, full_log_proba, fuse, nll
from lib.context import ContextFeatures
from lib.corruptions import CORRUPTIONS

PAVAN_DIR = Path(__file__).resolve().parent
INAT_DIR = PAVAN_DIR / "data" / "inat"


def load_logits(path: Path, ids: list[int]):
    z = np.load(path)
    idx = pd.Series(np.arange(len(z["gbif_id"])), index=z["gbif_id"]).loc[ids].to_numpy()
    quality = z["quality"][idx] if "quality" in z.files else np.ones((len(ids), 3), dtype=np.float32)
    return z["logits"][idx], quality


def gated_weight(quality: np.ndarray, w: tuple[float, float, float]) -> np.ndarray:
    return w[0] + w[1] * (1 - quality[:, 0]) + w[2] * (1 - quality[:, 1])


def fuse_per_sample(img_logp, ctx_logp, log_prior, w_vec):
    return log_softmax(img_logp + w_vec[:, None] * (ctx_logp - log_prior), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", required=True, choices=["random", "temporal", "spatial"])
    parser.add_argument("--context", default="all", choices=list(COMBOS))
    args = parser.parse_args()

    class_names = list(json.loads((INAT_DIR / "classes.json").read_text()))
    ctx = ContextFeatures()
    splits = pd.read_csv(INAT_DIR / "splits.csv").set_index("gbif_id")[f"split_{args.setting}"]
    labels = pd.read_csv(INAT_DIR / "observations.csv").set_index("gbif_id")["label"]
    ok = ctx.available()
    ids = {s: sorted(i for i in splits.index[splits == s] if i in ok) for s in ("train", "val", "test")}
    y = {s: labels.loc[ids[s]].to_numpy() for s in ids}
    prior = np.bincount(y["train"], minlength=len(class_names)) + 1.0
    log_prior = np.log(prior / prior.sum())

    groups = COMBOS[args.context]
    model = fit_context_model(ctx.build(ids["train"], groups), y["train"], ctx.build(ids["val"], groups), y["val"], 0)
    ctx_logp = {s: full_log_proba(model, ctx.build(ids[s], groups), len(class_names)) for s in ("val", "test")}

    conditions = [("none", 0)] + [(c, s) for c in CORRUPTIONS for s in (1, 2, 3)]
    rows, test_logps = [], {}
    for run_dir in sorted((PAVAN_DIR / "runs").glob(f"inat_image_{args.setting}_seed*")):
        clean = {s: load_logits(run_dir / "features_all.npz", ids[s])[0] for s in ("val", "test")}
        t_clean = fit_temperature(clean["val"], y["val"])
        w_clean = best_weight(log_softmax(clean["val"] / t_clean, axis=1), ctx_logp["val"], log_prior, y["val"])

        data = {}
        for c, sev in conditions:
            if c == "none":
                data[(c, sev)] = {s: (clean[s], np.ones((len(ids[s]), 3), dtype=np.float32)) for s in ("val", "test")}
            else:
                f = run_dir / f"features_{c}_s{sev}.npz"
                data[(c, sev)] = {s: load_logits(f, ids[s]) for s in ("val", "test")}

        # Fit the quality gate once on pooled val (clean + every corruption), clean temperature.
        val_img = np.concatenate([log_softmax(d["val"][0] / t_clean, axis=1) for d in data.values()])
        val_q = np.concatenate([d["val"][1] for d in data.values()])
        val_ctx = np.concatenate([ctx_logp["val"]] * len(data))
        val_y = np.concatenate([y["val"]] * len(data))
        grid = itertools.product(np.arange(0, 1.51, 0.1), np.arange(0, 2.01, 0.25), np.arange(0, 2.01, 0.25))
        w_gate = min(grid, key=lambda w: nll(fuse_per_sample(val_img, val_ctx, log_prior, gated_weight(val_q, w)), val_y))

        for (c, sev), d in data.items():
            (lv, qv), (lt, qt) = d["val"], d["test"]
            img_test = log_softmax(lt / t_clean, axis=1)
            t_or = fit_temperature(lv, y["val"])
            img_val_or, img_test_or = log_softmax(lv / t_or, axis=1), log_softmax(lt / t_or, axis=1)
            w_or = best_weight(img_val_or, ctx_logp["val"], log_prior, y["val"])
            preds = {
                "image": img_test,
                "clean_tuned": fuse(img_test, ctx_logp["test"], log_prior, w_clean),
                "quality_gated": fuse_per_sample(img_test, ctx_logp["test"], log_prior, gated_weight(qt, w_gate)),
                "oracle": fuse(img_test_or, ctx_logp["test"], log_prior, w_or),
            }
            for method, lp in preds.items():
                test_logps.setdefault(f"{c}_s{sev}__{method}", []).append(lp)
                rows.append({"setting": args.setting, "seed_run": run_dir.name, "corruption": c, "severity": sev,
                             "method": method, "accuracy": float((lp.argmax(1) == y["test"]).mean()),
                             "nll": nll(lp, y["test"]), "mean_sharpness": float(qt[:, 0].mean()),
                             "oracle_weight": w_or if method == "oracle" else np.nan,
                             "gate": json.dumps([round(float(v), 2) for v in w_gate]) if method == "quality_gated" else ""})

    df = pd.DataFrame(rows)
    out_dir = PAVAN_DIR / "runs" / "fusion_corrupt"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.setting}_{args.context}.csv", index=False)
    # Seed-averaged test log-probabilities per condition/method, for paired bootstrap CIs
    # (analysis/corrupt_ci.py).
    np.savez_compressed(out_dir / f"{args.setting}_{args.context}_test_logps.npz", gbif_id=np.array(ids["test"]),
                        label=y["test"], **{k: log_softmax(np.mean(v, 0), axis=1) for k, v in test_logps.items()})
    pd.set_option("display.width", 200)
    acc = df.pivot_table(index=["corruption", "severity"], columns="method", values="accuracy", aggfunc="mean")
    acc["gain_gated_vs_image"] = acc["quality_gated"] - acc["image"]
    print(f"[{args.setting}] context={args.context}: test accuracy (mean over seeds)")
    print(acc[["image", "clean_tuned", "quality_gated", "oracle", "gain_gated_vs_image"]].round(3).to_string())
    print("\noracle context weight by condition:")
    print(df[df.method == "oracle"].groupby(["corruption", "severity"])["oracle_weight"].mean().round(2).unstack().to_string())
    print("\nquality gate (w0, w_sharpness, w_exposure) per seed:", df[df.method == "quality_gated"]["gate"].unique().tolist())


if __name__ == "__main__":
    main()
