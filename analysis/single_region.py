"""Single-region late fusion: does the picture change once location cannot guess the continent?

Several classes are almost confined to one continent (cedar-apple rust: North America only;
plum pockets and stem rust: Europe), so in the global analysis location + season can win partly
by guessing the continent. Here every analysis is repeated within Europe and within North
America separately:

  * observations outside the region are dropped from train / val / test of each split setting;
  * only classes with >= MIN_TRAIN training and >= MIN_TEST test observations in that region and
    setting are kept; observations of other classes are dropped, and the image model's logits are
    restricted to the kept classes (as if the app knew the regional class list);
  * context models are refitted on the regional training data, and temperature / fusion weight
    are re-tuned on the regional validation data, exactly as in fusion.py.

Clean photos: all context combinations of interest. Degraded photos: image vs + location &
season vs + all context (oracle tuning as in fusion_corrupt.py) at every severity.
Differences: paired bootstrap over test observations on seed-averaged log-probabilities.

Outputs: runs/analysis/single_region/{results,comparisons,degraded,by_confidence}.csv, classes.json

Usage (from the repository root):
    python analysis/single_region.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion import (COMBOS, best_weight, fit_context_model, fit_temperature, fuse,  # noqa: E402
                    nll, paired_bootstrap)
from lib.context import ContextFeatures  # noqa: E402
from lib.corruptions import CORRUPTIONS  # noqa: E402

PAVAN = Path(__file__).resolve().parents[1]
INAT = PAVAN / "data" / "inat"
OUT = PAVAN / "runs" / "analysis" / "single_region"
REGIONS = ("EUROPE", "NORTH_AMERICA")
SETTINGS = ("random", "temporal", "spatial")
MIN_TRAIN, MIN_TEST = 30, 10
CLEAN_COMBOS = ("where_when", "weather", "where_when_weather", "where_when_knowledge",
                "where_when_anomaly", "all_plus_anomaly")
DEGRADED_COMBOS = ("where_when", "all_plus_anomaly")
COMPARISONS = [
    ("image+where_when", "image"),
    ("image+all_plus_anomaly", "image"),
    ("image+where_when_weather", "image+where_when"),
    ("image+where_when_knowledge", "image+where_when"),
    ("image+where_when_anomaly", "image+where_when"),
    ("image+all_plus_anomaly", "image+where_when"),
]


def load_logits(path: Path, ids: list[int]) -> np.ndarray:
    z = np.load(path)
    idx = pd.Series(np.arange(len(z["gbif_id"])), index=z["gbif_id"]).loc[ids].to_numpy()
    return z["logits"][idx]


def ctx_log_proba(model, x, n_kept: int) -> np.ndarray:
    out = np.full((len(x), n_kept), np.log(1e-6))
    out[:, model.classes_] = np.log(np.clip(model.predict_proba(x), 1e-6, 1.0))
    return log_softmax(out, axis=1)


def seed_avg(logps: list[np.ndarray]) -> np.ndarray:
    return log_softmax(np.mean(logps, 0), axis=1)


def run_one(region: str, setting: str, ctx: ContextFeatures, obs: pd.DataFrame, splits: pd.DataFrame,
            class_names: list[str]):
    split = splits[f"split_{setting}"]
    in_region = obs.index[obs["continent"] == region]
    ok = ctx.available()
    ids = {s: sorted(i for i in in_region if split.get(i) == s and i in ok) for s in ("train", "val", "test")}
    lab = obs["label"]
    n_tr = np.bincount(lab.loc[ids["train"]], minlength=len(class_names))
    n_te = np.bincount(lab.loc[ids["test"]], minlength=len(class_names))
    kept = [c for c in range(len(class_names)) if n_tr[c] >= MIN_TRAIN and n_te[c] >= MIN_TEST]
    remap = {c: k for k, c in enumerate(kept)}
    ids = {s: [i for i in v if lab.loc[i] in remap] for s, v in ids.items()}
    y = {s: np.array([remap[lab.loc[i]] for i in v]) for s, v in ids.items()}
    prior = np.bincount(y["train"], minlength=len(kept)) + 1.0
    log_prior = np.log(prior / prior.sum())
    info = {"classes": [class_names[c] for c in kept],
            "dropped": [class_names[c] for c in range(len(class_names)) if c not in remap],
            **{f"n_{s}": len(v) for s, v in ids.items()}}
    print(f"[{region} / {setting}] {len(kept)} classes, " + ", ".join(f"{s} {len(v)}" for s, v in ids.items()),
          "| dropped:", info["dropped"])

    combos = sorted(set(CLEAN_COMBOS) | set(DEGRADED_COMBOS))
    ctx_lp, rows = {}, []
    for combo in combos:
        g = COMBOS[combo]
        model = fit_context_model(ctx.build(ids["train"], g), y["train"], ctx.build(ids["val"], g), y["val"], 0)
        ctx_lp[combo] = {s: ctx_log_proba(model, ctx.build(ids[s], g), len(kept)) for s in ("val", "test")}
        rows.append({"model": f"context:{combo}", "seed": "-",
                     "accuracy": float((ctx_lp[combo]["test"].argmax(1) == y["test"]).mean()),
                     "nll": nll(ctx_lp[combo]["test"], y["test"])})

    clean_lps: dict[str, list] = {}
    degr_lps: dict[tuple, list] = {}
    for run_dir in sorted((PAVAN / "runs").glob(f"inat_image_{setting}_seed*")):
        full_test = load_logits(run_dir / "features_all.npz", ids["test"])
        # How much does knowing the regional class list alone help? (argmax over all 16 classes)
        rows.append({"model": "image_all_classes", "seed": run_dir.name,
                     "accuracy": float((full_test.argmax(1) == np.array(kept)[y["test"]]).mean())})
        logits = {s: load_logits(run_dir / "features_all.npz", ids[s])[:, kept] for s in ("val", "test")}
        t = fit_temperature(logits["val"], y["val"])
        img = {s: log_softmax(logits[s] / t, axis=1) for s in logits}
        preds = {"image": (img["test"], np.nan)}
        for combo in CLEAN_COMBOS:
            w = best_weight(img["val"], ctx_lp[combo]["val"], log_prior, y["val"])
            preds[f"image+{combo}"] = (fuse(img["test"], ctx_lp[combo]["test"], log_prior, w), w)
        for name, (lp, w) in preds.items():
            clean_lps.setdefault(name, []).append(lp)
            rows.append({"model": name, "seed": run_dir.name, "accuracy": float((lp.argmax(1) == y["test"]).mean()),
                         "nll": nll(lp, y["test"]), "context_weight": w})

        # Degraded photos, oracle tuning (temperature and weight re-tuned on degraded val).
        for c in CORRUPTIONS:
            for sev in (1, 2, 3):
                f = run_dir / f"features_{c}_s{sev}.npz"
                lv, lt = (load_logits(f, ids[s])[:, kept] for s in ("val", "test"))
                t_c = fit_temperature(lv, y["val"])
                iv, it = log_softmax(lv / t_c, axis=1), log_softmax(lt / t_c, axis=1)
                degr_lps.setdefault((c, sev, "image"), []).append(it)
                for combo in DEGRADED_COMBOS:
                    w = best_weight(iv, ctx_lp[combo]["val"], log_prior, y["val"])
                    degr_lps.setdefault((c, sev, f"image+{combo}"), []).append(
                        fuse(it, ctx_lp[combo]["test"], log_prior, w))

    base = {"region": region, "setting": setting}
    results = pd.DataFrame(rows).assign(**base)
    clean_avg = {k: seed_avg(v) for k, v in clean_lps.items()}
    comps = []
    for a, b in COMPARISONS:
        r = paired_bootstrap(clean_avg[a], clean_avg[b], y["test"])
        comps.append({**base, "comparison": f"{a} vs {b}", "delta_acc": r["delta_accuracy"],
                      "ci_lo": r["delta_accuracy_ci95"][0], "ci_hi": r["delta_accuracy_ci95"][1],
                      "delta_nll": r["delta_nll"]})

    degr = []
    for c in ["none"] + list(CORRUPTIONS):
        for sev in ((0,) if c == "none" else (1, 2, 3)):
            if c == "none":
                lp = {m: clean_avg[m] for m in ("image", "image+where_when", "image+all_plus_anomaly")}
            else:
                lp = {m: seed_avg(degr_lps[(c, sev, m)]) for m in ("image", "image+where_when", "image+all_plus_anomaly")}
            acc = {m: float((v.argmax(1) == y["test"]).mean()) for m, v in lp.items()}
            loc = paired_bootstrap(lp["image+where_when"], lp["image"], y["test"])
            wx = paired_bootstrap(lp["image+all_plus_anomaly"], lp["image+where_when"], y["test"])
            degr.append({**base, "corruption": c, "severity": sev, "acc_image": acc["image"],
                         "acc_where_when": acc["image+where_when"], "acc_all": acc["image+all_plus_anomaly"],
                         "gain_loc": loc["delta_accuracy"], "gain_loc_lo": loc["delta_accuracy_ci95"][0],
                         "gain_loc_hi": loc["delta_accuracy_ci95"][1],
                         "weather_beyond": wx["delta_accuracy"], "weather_beyond_lo": wx["delta_accuracy_ci95"][0],
                         "weather_beyond_hi": wx["delta_accuracy_ci95"][1]})

    conf = np.exp(clean_avg["image"].max(1))
    conf_rows = []
    for lo, hi in [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        conf_rows.append({**base, "bin": f"[{lo:.2f}, {min(hi, 1):.2f})", "n": int(m.sum()),
                          **{k: float((clean_avg[k][m].argmax(1) == y["test"][m]).mean()) if m.any() else np.nan
                             for k in ("image", "image+where_when", "image+all_plus_anomaly")}})
    return results, pd.DataFrame(comps), pd.DataFrame(degr), pd.DataFrame(conf_rows), info


def main():
    class_names = list(json.loads((INAT / "classes.json").read_text()))
    obs = pd.read_csv(INAT / "observations.csv").set_index("gbif_id")
    splits = pd.read_csv(INAT / "splits.csv").set_index("gbif_id")
    ctx = ContextFeatures()
    outs, infos = [[], [], [], []], {}
    for region in REGIONS:
        for setting in SETTINGS:
            *frames, info = run_one(region, setting, ctx, obs, splits, class_names)
            for lst, f in zip(outs, frames):
                lst.append(f)
            infos[f"{region}/{setting}"] = info
    OUT.mkdir(parents=True, exist_ok=True)
    results, comps, degr, conf = (pd.concat(x, ignore_index=True) for x in outs)
    results.to_csv(OUT / "results.csv", index=False)
    comps.to_csv(OUT / "comparisons.csv", index=False)
    degr.to_csv(OUT / "degraded.csv", index=False)
    conf.to_csv(OUT / "by_confidence.csv", index=False)
    (OUT / "classes.json").write_text(json.dumps(infos, indent=2))

    pd.set_option("display.width", 220)
    acc = results[results.seed != "-"].groupby(["region", "setting", "model"]).accuracy.agg(["mean", "std"]).mul(100).round(1)
    print("\nclean test accuracy (mean, std over seeds):\n", acc.unstack(["region", "setting"])["mean"].to_string())
    print("\ncontext only:\n", results[results.seed == "-"].pivot_table(index="model", columns=["region", "setting"],
                                                                        values="accuracy").mul(100).round(1).to_string())
    c = comps.assign(d=lambda d: d.apply(lambda r: f"{100*r.delta_acc:+.1f} [{100*r.ci_lo:+.1f}, {100*r.ci_hi:+.1f}]", axis=1))
    print("\nclean comparisons (pp, 95% CI):\n", c.pivot_table(index="comparison", columns=["region", "setting"],
                                                                values="d", aggfunc="first").to_string())
    d = degr.assign(loc=lambda d: d.apply(lambda r: f"{100*r.gain_loc:+.1f}{'*' if r.gain_loc_lo > 0 or r.gain_loc_hi < 0 else ''}", axis=1),
                    wx=lambda d: d.apply(lambda r: f"{100*r.weather_beyond:+.1f}{'*' if r.weather_beyond_lo > 0 or r.weather_beyond_hi < 0 else ''}", axis=1))
    print("\ndegraded: gain from location & season (* = CI excludes 0):\n",
          d.pivot_table(index=["corruption", "severity"], columns=["region", "setting"], values="loc", aggfunc="first").to_string())
    print("\ndegraded: weather beyond location & season:\n",
          d.pivot_table(index=["corruption", "severity"], columns=["region", "setting"], values="wx", aggfunc="first").to_string())
    print("\nby image confidence:\n", conf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
