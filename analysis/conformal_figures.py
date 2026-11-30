"""Figures/tables for the PlantDoc conformal companion note, plus class-conditional conformal.

Reads runs/conformal/exp_*.csv (conformal.py) and recomputes, for the same PlantDoc leaf
cal/test split, marginal vs class-conditional ("Mondrian") APS at alpha = 0.1 with field
calibration, so per-class coverage can be compared.

Outputs: paper/conformal/figures/*.pdf|png, paper/conformal/tables/*.tex

Usage (from the repository root):
    python analysis/conformal_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.make_figures import BLUE, GREY, INK2, ORANGE, AQUA, COL1, COL2, plt  # noqa: E402  (shared style)
from conformal import aps_cumulative, aps_scores, calibrated_probs, conformal_quantile, load_runs  # noqa: E402

PAVAN = Path(__file__).resolve().parents[1]
OUT = PAVAN / "paper" / "conformal"
ALPHA = 0.1


def save(fig, name):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / f"{name}.pdf")
    fig.savefig(OUT / "figures" / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def short(name: str) -> str:
    return (name.replace("Tomato__Tomato_", "Tomato ").replace("Tomato_", "Tomato ").replace("Pepper__bell___", "Pepper ")
            .replace("Potato___", "Potato ").replace("_", " ").replace("YellowLeaf  Curl Virus", "yellow leaf curl")
            .replace("Bacterial spot", "bact. spot").replace("Septoria leaf spot", "Septoria"))


def fig_budget():
    b = pd.read_csv(PAVAN / "runs/conformal/exp_B.csv")
    b = b[(b.method == "aps") & (b.alpha == ALPHA)]
    a = pd.read_csv(PAVAN / "runs/conformal/exp_A.csv")
    lab = a[(a.method == "aps") & (a.alpha == ALPHA) & (a["eval"] == "plantdoc_test")][["coverage", "mean_set_size"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"wspace": 0.3})
    for cal, color, label in (("plantdoc_n", ORANGE, "Field calibration ($n$ PlantDoc leaves)"),
                              ("plantvillage_val+plantdoc_n", BLUE, "Lab val + $n$ field leaves")):
        g = b[b.calibration == cal].groupby("n_field")[["coverage_mean", "coverage_p05", "mean_set_size"]].mean()
        axes[0].plot(g.index, g.coverage_mean, marker="o", ms=3.5, color=color, label=label)
        axes[0].fill_between(g.index, g.coverage_p05, g.coverage_mean, color=color, alpha=0.15, lw=0)
        axes[1].plot(g.index, g.mean_set_size, marker="o", ms=3.5, color=color, label=label)
    axes[0].axhline(1 - ALPHA, color=INK2, lw=0.8, ls=":")
    axes[0].axhline(lab.coverage, color=GREY, lw=1.2, ls="--")
    axes[0].text(1000, lab.coverage + 0.02, "lab calibration only", color=GREY, ha="right", fontsize=7)
    axes[0].text(1000, 1 - ALPHA - 0.045, "target 90%", color=INK2, ha="right", fontsize=7)
    axes[1].axhline(lab.mean_set_size, color=GREY, lw=1.2, ls="--")
    for ax, ylab in zip(axes, ("Coverage on field test leaves", "Mean set size (of 15 classes)")):
        ax.set_xscale("log")
        ax.set_xlabel("Labelled field leaves used for calibration ($n$)")
        ax.set_ylabel(ylab)
    axes[0].set_ylim(0.3, 1.02)
    axes[1].set_ylim(0, 15.5)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2)
    save(fig, "figC1_budget")


def mondrian(runs, leaf, class_names):
    """Marginal vs class-conditional APS (alpha=0.1), field calibration on the full cal pool."""
    y = leaf["label"].to_numpy()
    in_space, is_cal = y >= 0, (leaf["split"] == "cal").to_numpy()
    cal_idx, test_idx = np.where(in_space & is_cal)[0], np.where(in_space & ~is_cal)[0]
    rows = []
    for r_i, run in enumerate(runs):
        rng = np.random.default_rng(r_i)
        p_cal, p_test, _ = calibrated_probs(run["pdoc"][cal_idx], y[cal_idx], run["pdoc"][test_idx])
        s_cal = aps_scores(p_cal, y[cal_idx], rng)
        cum_test = aps_cumulative(p_test, rng)
        marginal = cum_test <= conformal_quantile(s_cal, ALPHA)
        cond = np.zeros_like(marginal)
        for c in np.unique(y[cal_idx]):
            q_c = conformal_quantile(s_cal[y[cal_idx] == c], ALPHA)
            cond[:, c] = cum_test[:, c] <= q_c
        yt = y[test_idx]
        for name, sets in (("marginal", marginal), ("class_conditional", cond)):
            covered = sets[np.arange(len(yt)), yt]
            for c in np.unique(yt):
                m = yt == c
                rows.append({"run": run["name"], "method": name, "class": class_names[c], "n_test": int(m.sum()),
                             "n_cal": int((y[cal_idx] == c).sum()), "coverage": covered[m].mean(),
                             "set_size": sets[m].sum(1).mean()})
            rows.append({"run": run["name"], "method": name, "class": "ALL", "n_test": len(yt),
                         "n_cal": len(cal_idx), "coverage": covered.mean(), "set_size": sets.sum(1).mean()})
    return pd.DataFrame(rows)


def fig_per_class(mond: pd.DataFrame):
    d = pd.read_csv(PAVAN / "runs/conformal/exp_D.csv")
    lab = d[(d.calibration == "plantvillage_val") & (d["eval"] == "plantdoc_test")].groupby("class").coverage.mean()
    m = mond[mond["class"] != "ALL"].groupby(["method", "class"]).coverage.mean().unstack(0)
    order = m.sort_values("marginal").index
    fig, ax = plt.subplots(figsize=(COL1 + 0.6, 2.9))
    y = np.arange(len(order))
    for col, series, color, label in ((0, lab, GREY, "Lab calibration"), (1, m["marginal"], ORANGE, "Field, marginal"),
                                      (2, m["class_conditional"], AQUA, "Field, class-conditional")):
        ax.plot(series.loc[order], y + (1 - col) * 0.22, "o", ms=4, color=color, label=label)
    ax.axvline(1 - ALPHA, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(y, [short(c) for c in order])
    ax.set_xlabel("Per-class coverage on field test leaves ($\\alpha$ = 0.1)")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.6, fontsize=6.5)
    save(fig, "figC2_per_class")


def tables(mond: pd.DataFrame):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(PAVAN / "runs/conformal/exp_C.csv").groupby(["alpha", "crop_given"])[["top1_accuracy", "coverage", "mean_set_size"]].mean()
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"$\alpha$ & Crop given & Top-1 acc. (\%) & Coverage (\%) & Mean set size \\", r"\midrule"]
    for (alpha, given), r in c.iterrows():
        lines.append(f"{alpha:.2f} & {'yes' if given else 'no'} & {100 * r.top1_accuracy:.1f} & {100 * r.coverage:.1f} & {r.mean_set_size:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables" / "tab_crop.tex").write_text("\n".join(lines) + "\n")

    a = pd.read_csv(PAVAN / "runs/conformal/exp_A.csv").groupby(["method", "alpha", "eval"])[["coverage", "mean_set_size", "empty_sets"]].mean()
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Score & $\alpha$ & \multicolumn{2}{c}{PlantVillage test} & \multicolumn{2}{c}{PlantDoc test} \\",
             r" & & Coverage & Size & Coverage & Size \\", r"\midrule"]
    for method in ("lac", "aps"):
        for alpha in (0.05, 0.1, 0.2):
            pv, pd_ = a.loc[(method, alpha, "plantvillage_test")], a.loc[(method, alpha, "plantdoc_test")]
            lines.append(f"{method.upper()} & {alpha:.2f} & {100 * pv.coverage:.1f} & {pv.mean_set_size:.2f} & "
                         f"{100 * pd_.coverage:.1f} & {pd_.mean_set_size:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables" / "tab_lab_calibration.tex").write_text("\n".join(lines) + "\n")

    s = mond.groupby(["method", "class"])[["coverage", "set_size"]].mean().unstack(0)
    print("\nMondrian vs marginal (field calibration, alpha=0.1):")
    print(s.round(3).to_string())
    worst = mond[mond["class"] != "ALL"].groupby(["method", "class"]).coverage.mean().groupby("method").min()
    print("worst-class coverage:", worst.round(3).to_dict())


def main():
    class_names = json.loads((PAVAN / "data/splits/classes.json").read_text())
    leaf = pd.read_csv(PAVAN / "data/splits/plantdoc_leaf.csv")
    runs = load_runs(leaf)
    mond = mondrian(runs, leaf, class_names)
    (PAVAN / "runs/conformal").mkdir(exist_ok=True)
    mond.to_csv(PAVAN / "runs/conformal/mondrian.csv", index=False)
    fig_budget()
    fig_per_class(mond)
    tables(mond)


if __name__ == "__main__":
    main()
