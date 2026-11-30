"""Conformal prediction for plant-disease diagnosis under lab -> field shift (CPU only).

A conformal predictor outputs a *set* of diseases that contains the true one with
probability >= 1 - alpha, provided calibration and test data are exchangeable.
This script measures what happens when that assumption breaks (PlantVillage -> PlantDoc)
and how cheaply it can be repaired.

Experiments (each over the 3 baseline seeds; PlantDoc = leaf crops, in-label-space only):
  A  calibrate on PlantVillage val -> coverage / set size on PlantVillage test and PlantDoc test
  B  calibrate on n labelled PlantDoc images from the "cal" pool (n = 5 ... all, 200 random
     draws each) -> coverage / set size on PlantDoc "test"; also mixed (PV val + n field)
  C  crop-conditioned sets: the user states the crop (pepper / potato / tomato); probabilities
     are renormalised over that crop's classes before conformalisation
  D  per-class coverage under A and B (which diseases silently lose coverage)
  E  out-of-label-space PlantDoc leaves (other crops): set sizes vs in-label-space leaves

Score functions: LAC (1 - p_true) and APS (adaptive prediction sets, randomised).
Temperature scaling is fitted on the same calibration data before conformalisation.

Outputs: runs/conformal/{exp_A.csv, exp_B.csv, exp_C.csv, exp_D.csv, exp_E.csv}

Usage (from the repository root):
    python conformal.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

PAVAN_DIR = Path(__file__).resolve().parent
RUN_GLOB = "effnetv2s_baseline_seed*"
BUDGETS = [5, 10, 20, 50, 100, 200, 500, 1000]
N_DRAWS = 200
ALPHAS = [0.05, 0.1, 0.2]


# ----------------------------------------------------------------------------- scores
def lac_scores(probs, y):
    return 1.0 - probs[np.arange(len(y)), y]


def aps_cumulative(probs, rng):
    """Per-class APS score: mass of classes ranked above + U * own mass (randomised)."""
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1) - sorted_p * rng.random((len(probs), 1))
    scores = np.empty_like(probs)
    np.put_along_axis(scores, order, cum, axis=1)
    return scores


def aps_scores(probs, y, rng):
    return aps_cumulative(probs, rng)[np.arange(len(y)), y]


def conformal_quantile(cal_scores, alpha):
    n = len(cal_scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:                    # too few calibration points: the set must be everything
        return np.inf
    return np.quantile(cal_scores, level, method="higher")


def predict_sets(probs, qhat, method, rng):
    if method == "lac":
        return (1.0 - probs) <= qhat
    return aps_cumulative(probs, rng) <= qhat


def calibrated_probs(logits_cal, y_cal, logits_test):
    def nll(t):
        lp = log_softmax(logits_cal / t, axis=1)
        return -lp[np.arange(len(y_cal)), y_cal].mean()
    t = minimize_scalar(nll, bounds=(0.05, 50), method="bounded").x
    return softmax(logits_cal / t, axis=1), softmax(logits_test / t, axis=1), t


def run_conformal(logits_cal, y_cal, logits_test, y_test, alpha, method, rng):
    p_cal, p_test, _ = calibrated_probs(logits_cal, y_cal, logits_test)
    scores = lac_scores(p_cal, y_cal) if method == "lac" else aps_scores(p_cal, y_cal, rng)
    sets = predict_sets(p_test, conformal_quantile(scores, alpha), method, rng)
    covered = sets[np.arange(len(y_test)), y_test]
    return sets, covered


# ----------------------------------------------------------------------------- data
def load_runs(leaf_csv: pd.DataFrame):
    runs = []
    for run_dir in sorted((PAVAN_DIR / "runs").glob(RUN_GLOB)):
        val, test = np.load(run_dir / "val_logits.npz"), np.load(run_dir / "test_logits.npz")
        pdoc = np.load(run_dir / "eval_plantdoc_leaf.npz")
        assert len(pdoc["labels"]) == len(leaf_csv), "eval_plantdoc_leaf.npz does not match plantdoc_leaf.csv"
        runs.append({"name": run_dir.name, "pv_val": (val["logits"], val["labels"]),
                     "pv_test": (test["logits"], test["labels"]), "pdoc": pdoc["logits"]})
    return runs


def crop_of(class_names):
    return np.array([n.split("_")[0] for n in class_names])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    args = parser.parse_args()

    class_names = json.loads((PAVAN_DIR / "data/splits/classes.json").read_text())
    crops = crop_of(class_names)
    leaf = pd.read_csv(PAVAN_DIR / "data/splits/plantdoc_leaf.csv")
    runs = load_runs(leaf)
    in_space = leaf["label"].to_numpy() >= 0
    is_cal = (leaf["split"] == "cal").to_numpy()
    y_pdoc = leaf["label"].to_numpy()
    cal_idx, test_idx = np.where(in_space & is_cal)[0], np.where(in_space & ~is_cal)[0]
    ood_idx = np.where(~in_space & ~is_cal)[0]
    out_dir = PAVAN_DIR / "runs" / "conformal"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} runs | PlantDoc leaf: cal {len(cal_idx)}, test {len(test_idx)}, out-of-space test {len(ood_idx)}")

    rows_a, rows_b, rows_c, rows_d, rows_e = [], [], [], [], []
    for r_i, run in enumerate(runs):
        rng = np.random.default_rng(r_i)
        (lv, yv), (lt, yt) = run["pv_val"], run["pv_test"]
        lp = run["pdoc"]
        for method in ("lac", "aps"):
            for alpha in ALPHAS:
                # A: lab calibration, evaluated in-domain and on the field.
                for target, (l_t, y_t) in {"plantvillage_test": (lt, yt), "plantdoc_test": (lp[test_idx], y_pdoc[test_idx])}.items():
                    sets, cov = run_conformal(lv, yv, l_t, y_t, alpha, method, rng)
                    rows_a.append({"run": run["name"], "method": method, "alpha": alpha, "eval": target,
                                   "coverage": cov.mean(), "mean_set_size": sets.sum(1).mean(),
                                   "empty_sets": (sets.sum(1) == 0).mean()})
                    if alpha == 0.1 and method == "aps":
                        for c in np.unique(y_t):
                            m = y_t == c
                            rows_d.append({"run": run["name"], "calibration": "plantvillage_val", "eval": target,
                                           "class": class_names[c], "n": int(m.sum()), "coverage": cov[m].mean()})
                # E: out-of-label-space leaves under lab calibration.
                if alpha == 0.1:
                    p_cal, p_ood, _ = calibrated_probs(lv, yv, lp[ood_idx])
                    _, p_in, _ = calibrated_probs(lv, yv, lp[test_idx])
                    s = lac_scores(p_cal, yv) if method == "lac" else aps_scores(p_cal, yv, rng)
                    q = conformal_quantile(s, alpha)
                    for kind, p in (("in_label_space", p_in), ("out_of_label_space", p_ood)):
                        size = predict_sets(p, q, method, rng).sum(1)
                        rows_e.append({"run": run["name"], "method": method, "leaves": kind,
                                       "mean_set_size": size.mean(), "singleton_rate": (size == 1).mean()})

                # B: field calibration with a budget of n labelled PlantDoc leaves.
                for n in [b for b in BUDGETS if b <= len(cal_idx)] + [len(cal_idx)]:
                    covs, sizes = [], []
                    covs_mix, sizes_mix = [], []
                    for _ in range(args.draws if n < len(cal_idx) else 1):
                        pick = rng.choice(cal_idx, size=n, replace=False)
                        sets, cov = run_conformal(lp[pick], y_pdoc[pick], lp[test_idx], y_pdoc[test_idx], alpha, method, rng)
                        covs.append(cov.mean()); sizes.append(sets.sum(1).mean())
                        mix_l = np.concatenate([lv, lp[pick]]); mix_y = np.concatenate([yv, y_pdoc[pick]])
                        sets_m, cov_m = run_conformal(mix_l, mix_y, lp[test_idx], y_pdoc[test_idx], alpha, method, rng)
                        covs_mix.append(cov_m.mean()); sizes_mix.append(sets_m.sum(1).mean())
                    for cal_name, cv, sz in (("plantdoc_n", covs, sizes), ("plantvillage_val+plantdoc_n", covs_mix, sizes_mix)):
                        rows_b.append({"run": run["name"], "method": method, "alpha": alpha, "calibration": cal_name,
                                       "n_field": n, "coverage_mean": np.mean(cv), "coverage_p05": np.percentile(cv, 5),
                                       "prob_coverage_below_target": np.mean(np.array(cv) < 1 - alpha),
                                       "mean_set_size": np.mean(sz)})

                # C: crop-conditioned sets (user supplies the crop), field calibration with all cal leaves.
                if method == "aps":
                    def restrict(logits, ys):
                        masked = logits.copy()
                        masked[crops[None, :] != crops[ys][:, None]] = -1e9
                        return masked
                    for conditioned in (False, True):
                        l_cal, l_test = lp[cal_idx], lp[test_idx]
                        if conditioned:
                            l_cal, l_test = restrict(l_cal, y_pdoc[cal_idx]), restrict(l_test, y_pdoc[test_idx])
                        sets, cov = run_conformal(l_cal, y_pdoc[cal_idx], l_test, y_pdoc[test_idx], alpha, method, rng)
                        acc = (l_test.argmax(1) == y_pdoc[test_idx]).mean()
                        rows_c.append({"run": run["name"], "alpha": alpha, "crop_given": conditioned, "top1_accuracy": acc,
                                       "coverage": cov.mean(), "mean_set_size": sets.sum(1).mean()})
                        if alpha == 0.1:
                            for c in np.unique(y_pdoc[test_idx]):
                                m = y_pdoc[test_idx] == c
                                rows_d.append({"run": run["name"],
                                               "calibration": "plantdoc_cal" + ("+crop" if conditioned else ""),
                                               "eval": "plantdoc_test", "class": class_names[c], "n": int(m.sum()),
                                               "coverage": cov[m].mean()})

    tables = {"A": rows_a, "B": rows_b, "C": rows_c, "D": rows_d, "E": rows_e}
    dfs = {k: pd.DataFrame(v) for k, v in tables.items()}
    for k, df in dfs.items():
        df.to_csv(out_dir / f"exp_{k}.csv", index=False)

    pd.set_option("display.width", 200)
    a = dfs["A"]
    print("\nA) Calibrated on PlantVillage val (mean over seeds):")
    print(a.groupby(["method", "alpha", "eval"])[["coverage", "mean_set_size"]].mean().round(3).to_string())
    b = dfs["B"]
    b = b[(b["method"] == "aps") & (b["alpha"] == 0.1)]
    print("\nB) APS, alpha=0.1, calibrated on n field leaves (mean over seeds):")
    print(b.groupby(["calibration", "n_field"])[["coverage_mean", "coverage_p05", "prob_coverage_below_target", "mean_set_size"]]
          .mean().round(3).to_string())
    print("\nC) Crop-conditioned (APS, field calibration):")
    print(dfs["C"].groupby(["alpha", "crop_given"])[["top1_accuracy", "coverage", "mean_set_size"]].mean().round(3).to_string())
    d = dfs["D"]
    print("\nD) Per-class coverage at alpha=0.1 (APS), mean over seeds:")
    print(d.pivot_table(index="class", columns=["calibration", "eval"], values="coverage", aggfunc="mean").round(2).to_string())
    print("\nE) Set sizes, lab calibration, alpha=0.1:")
    print(dfs["E"].groupby(["method", "leaves"])[["mean_set_size", "singleton_rate"]].mean().round(3).to_string())
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
