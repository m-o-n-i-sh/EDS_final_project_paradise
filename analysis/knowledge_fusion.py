"""Knowledge-structured fusion: use weather only where plant pathology says it is informative.

Plant-pathology knowledge: on grape, apple and rose, some pathogens need free water / long leaf
wetness ("wet": downy mildew, black rot, scab, black spot) and others do not (powdery mildews).
A small logistic model learns p(wet-type pathogen | host, location, season, weather) on the
training observations of those hosts (analysis/host_groups.py). At fusion time its output only
re-weights diseases *within* a host:

    log p(y | I, C) = log p_T(y | I) + w (log p(y | where, when) - log p(y))
                      + beta * [log p(type(y) | host(y), C) - log p(type(y) | host(y))]   (y in host groups)

so the weather term cannot interfere with between-host decisions. w is the oracle weight of
the location/season model for each condition; beta is tuned on val for each condition (oracle)
and also fixed once on pooled val ("pooled").

Reported for clean and degraded photos (severity 3), seed-averaged log-probabilities, paired
bootstrap CIs vs image + location/season, overall and within host groups.
Output: runs/analysis/knowledge_fusion.csv

Usage (from the repository root):
    python analysis/knowledge_fusion.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.host_groups import HOSTS, features, fit_logreg  # noqa: E402
from fusion import COMBOS, best_weight, fit_context_model, fit_temperature, full_log_proba, fuse, nll  # noqa: E402
from fusion_corrupt import load_logits  # noqa: E402
from lib.context import ContextFeatures  # noqa: E402

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
OUT = PAVAN_DIR / "runs" / "analysis"
CONDITIONS = ["none_s0", "blur_s3", "lowres_s3", "noise_s3", "jpeg_s3", "dark_s3",
              "blur_s2", "lowres_s2", "noise_s2", "jpeg_s2", "dark_s2"]
BETAS = np.round(np.arange(0, 3.01, 0.25), 2)


def knowledge_term(p_wet: np.ndarray, hosts_prior: dict, class_info: dict, num_classes: int) -> np.ndarray:
    """(N, C) log-likelihood-ratio term; zero for classes outside the host groups."""
    term = np.zeros((len(next(iter(p_wet.values()))), num_classes))
    for c, (host, is_wet) in class_info.items():
        p = np.clip(p_wet[host] if is_wet else 1 - p_wet[host], 1e-4, 1 - 1e-4)
        prior = hosts_prior[host] if is_wet else 1 - hosts_prior[host]
        term[:, c] = np.log(p) - np.log(prior)
    return term


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    class_names = list(json.loads((INAT_DIR / "classes.json").read_text()))
    C = len(class_names)
    class_info = {class_names.index(k): (host, kind == "wet")
                  for host, parts in HOSTS.items() for kind, ks in parts.items() for k in ks}
    group_idx = list(class_info)
    ctx = ContextFeatures()
    labels = pd.read_csv(INAT_DIR / "observations.csv").set_index("gbif_id")["label"]
    rows = []
    for setting in ("random", "temporal", "spatial"):
        split = pd.read_csv(INAT_DIR / "splits.csv").set_index("gbif_id")[f"split_{setting}"]
        ok = ctx.available()
        ids = {s: sorted(i for i in split.index[split == s] if i in ok) for s in ("train", "val", "test")}
        y = {s: labels.loc[ids[s]].to_numpy() for s in ids}
        prior = np.bincount(y["train"], minlength=C) + 1.0
        log_prior = np.log(prior / prior.sum())

        ww = COMBOS["where_when"]
        m_ww = fit_context_model(ctx.build(ids["train"], ww), y["train"], ctx.build(ids["val"], ww), y["val"], 0)
        ctx_ww = {s: full_log_proba(m_ww, ctx.build(ids[s], ww), C) for s in ("val", "test")}

        # Within-host wet/dry model on training observations of the host-group classes.
        tr = [i for i, yy in zip(ids["train"], y["train"]) if yy in class_info]
        va = [i for i, yy in zip(ids["val"], y["val"]) if yy in class_info]
        host_of = lambda yy: class_info[yy][0]
        spec = ("where", "when", "weather")
        x_tr = features(ctx, tr, spec, np.array([host_of(labels[i]) for i in tr]))
        x_va = features(ctx, va, spec, np.array([host_of(labels[i]) for i in va]))
        wet_tr = np.array([class_info[labels[i]][1] for i in tr], dtype=int)
        wet_va = np.array([class_info[labels[i]][1] for i in va], dtype=int)
        scaler, lr = fit_logreg(x_tr, wet_tr, x_va, wet_va)
        hosts_prior = {h: float(np.mean([class_info[labels[i]][1] for i in tr if host_of(labels[i]) == h])) for h in HOSTS}

        # p(wet | host = h, context of the observation) for every observation and host.
        def p_wet_all(id_list):
            return {h: lr.predict_proba(scaler.transform(features(ctx, id_list, spec, np.array([h] * len(id_list)))))[:, 1]
                    for h in HOSTS}
        term = {s: knowledge_term(p_wet_all(ids[s]), hosts_prior, class_info, C) for s in ("val", "test")}

        seed_preds: dict[str, list] = {}
        betas_used = {}
        for run_dir in sorted((PAVAN_DIR / "runs").glob(f"inat_image_{setting}_seed*")):
            for cond in CONDITIONS:
                corruption, sev = cond.rsplit("_s", 1)
                f = run_dir / ("features_all.npz" if corruption == "none" else f"features_{corruption}_s{sev}.npz")
                lv, lt = load_logits(f, ids["val"])[0], load_logits(f, ids["test"])[0]
                t = fit_temperature(lv, y["val"])
                iv, it = log_softmax(lv / t, axis=1), log_softmax(lt / t, axis=1)
                w = best_weight(iv, ctx_ww["val"], log_prior, y["val"])
                base_v, base_t = fuse(iv, ctx_ww["val"], log_prior, w), fuse(it, ctx_ww["test"], log_prior, w)
                beta = min(BETAS, key=lambda b: nll(log_softmax(base_v + b * term["val"], axis=1), y["val"]))
                betas_used.setdefault(cond, []).append(beta)
                for name, lp in (("image", it), ("image+where_when", base_t),
                                 ("image+where_when+knowledge_weather", log_softmax(base_t + beta * term["test"], axis=1))):
                    seed_preds.setdefault(f"{cond}|{name}", []).append(lp)

        rng = np.random.default_rng(0)
        in_group = np.isin(y["test"], group_idx)
        for cond in CONDITIONS:
            avg = {name: log_softmax(np.mean(seed_preds[f"{cond}|{name}"], 0), axis=1)
                   for name in ("image", "image+where_when", "image+where_when+knowledge_weather")}
            correct = {k: v.argmax(1) == y["test"] for k, v in avg.items()}
            for scope, mask in (("all", np.ones_like(in_group)), ("host_groups", in_group)):
                idx = np.where(mask)[0]
                boot = rng.choice(idx, (2000, len(idx)))
                d = correct["image+where_when+knowledge_weather"][boot].mean(1) - correct["image+where_when"][boot].mean(1)
                rows.append({"setting": setting, "condition": cond, "scope": scope, "n": len(idx),
                             **{k: float(v[mask].mean()) for k, v in correct.items()},
                             "delta_knowledge": float(np.mean(d)), "ci_lo": float(np.percentile(d, 2.5)),
                             "ci_hi": float(np.percentile(d, 97.5)), "beta_mean": float(np.mean(betas_used[cond]))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "knowledge_fusion.csv", index=False)
    pd.set_option("display.width", 220)
    df["delta [CI]"] = df.apply(lambda r: f"{100 * r.delta_knowledge:+.1f} [{100 * r.ci_lo:+.1f},{100 * r.ci_hi:+.1f}]", axis=1)
    print(df[["setting", "condition", "scope", "n", "image", "image+where_when", "image+where_when+knowledge_weather",
              "delta [CI]", "beta_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
