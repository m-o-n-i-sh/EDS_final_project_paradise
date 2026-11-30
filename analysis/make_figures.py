"""Build every paper figure (PDF + PNG) and LaTeX table from saved results.

Inputs: data/inat/*, runs/fusion/<setting>/{results.csv,test_logps.npz}, runs/fusion_corrupt/*,
runs/analysis/*, runs/mm_*/metrics.json.  Outputs: paper/figures/*.pdf|png, paper/tables/*.tex

Colour roles (reference palette, first three categorical slots, CVD-validated all-pairs):
    image only = grey, + location/season = blue, + all context = orange;
    splits: random = blue, temporal = orange, spatial = aqua;  wet = blue, dry = orange.

Usage (from the repository root):
    python analysis/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.host_groups import HOSTS  # noqa: E402
from fusion import paired_bootstrap  # noqa: E402
from lib.context import ContextFeatures  # noqa: E402

PAVAN = Path(__file__).resolve().parents[1]
INAT = PAVAN / "data" / "inat"
FIG = PAVAN / "paper" / "figures"
TAB = PAVAN / "paper" / "tables"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, LIGHT, INK, INK2 = "#8a8985", "#e4e3df", "#0b0b0b", "#52514e"
SPLIT_COLOR = {"random": BLUE, "temporal": ORANGE, "spatial": AQUA}
SPLIT_LABEL = {"random": "Random", "temporal": "Temporal (2026)", "spatial": "Spatial (tiles)"}
SETTINGS = ("random", "temporal", "spatial")
COL1, COL2 = 3.4, 7.0   # single / double column width (inches)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": LIGHT, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def classes() -> dict:
    return json.loads((INAT / "classes.json").read_text())


# ----------------------------------------------------------------------------- figure 1: map
def fig_map() -> None:
    obs = pd.read_csv(INAT / "observations.csv")
    host_of = {c: h for h, parts in HOSTS.items() for ks in parts.values() for c in ks}
    obs["host"] = obs["class_key"].map(host_of).fillna("other")
    land = json.loads((PAVAN / "data/external/naturalearth/ne_110m_land.geojson").read_text())
    fig, ax = plt.subplots(figsize=(COL2, 3.0))
    for feat in land["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ax.add_patch(Polygon(np.array(poly[0]), closed=True, facecolor="#f1f0ec", edgecolor="#d6d5cf", lw=0.4))
    style = {"other": (GREY, "Other 10 classes", 2), "grape": (BLUE, "Grape (3)", 5),
             "apple": (ORANGE, "Apple (2)", 5), "rose": (AQUA, "Rose (2)", 5)}
    for host in ("other", "rose", "apple", "grape"):
        d = obs[obs["host"] == host]
        color, label, size = style[host]
        ax.scatter(d["lon"], d["lat"], s=size, c=color, lw=0, alpha=0.55 if host == "other" else 0.85,
                   label=f"{label}: {len(d):,} obs.", rasterized=True)
    ax.set_xlim(-170, 180)
    ax.set_ylim(-50, 72)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, markerscale=2.5, handletextpad=0.3)
    save(fig, "fig1_map")


# ----------------------------------------------------------------------------- figure 2: weather wet vs dry
def fig_weather_wet_dry() -> None:
    ctx = ContextFeatures()
    desc = pd.read_csv(PAVAN / "runs/analysis/host_groups_descriptive.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3))
    for ax, (var, label) in zip(axes, [("precip_14d", "Rain, last 14 days (mm)"),
                                       ("wet_hours_14d", "Wet hours, last 14 days")]):
        positions, ticks = [], []
        for k, host in enumerate(HOSTS):
            for j, kind in enumerate(("wet", "dry")):
                ids = ctx.obs.index[ctx.obs["class_key"].isin(HOSTS[host][kind])]
                vals = ctx.summary.loc[ids, var].dropna().to_numpy()
                pos = k * 3 + j
                bp = ax.boxplot(vals, positions=[pos], widths=0.7, patch_artist=True, showfliers=False,
                                medianprops={"color": INK, "lw": 1.2}, whiskerprops={"color": INK2, "lw": 0.8},
                                capprops={"color": INK2, "lw": 0.8})
                bp["boxes"][0].set(facecolor=BLUE if kind == "wet" else ORANGE, edgecolor="white", alpha=0.9)
            row = desc[(desc.host == host) & (desc.variable == var)].iloc[0]
            p = row.p_value
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            ticks.append((k * 3 + 0.5, f"{host.capitalize()}\nr = {row.rank_biserial:+.2f}\n{ptxt}"))
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    fig.legend(handles, ["Wet-weather pathogen", "Dry-tolerant pathogen (powdery mildew)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    fig.tight_layout()
    save(fig, "fig2_weather_wet_dry")


# ----------------------------------------------------------------------------- figure 3: main results
MAIN_MODELS = [
    ("image+where_when", "+ location & season"),
    ("image+weather", "+ weather"),
    ("image+knowledge", "+ epidemiological indices"),
    ("image+anomaly", "+ weather anomaly"),
    ("image+where_when_weather", "+ loc./season + weather"),
    ("image+where_when_knowledge", "+ loc./season + indices"),
    ("image+where_when_anomaly", "+ loc./season + anomaly"),
    ("image+all_plus_anomaly", "+ all context"),
]


def load_fusion_logps(setting: str) -> dict:
    z = np.load(PAVAN / "runs/fusion" / setting / "test_logps.npz")
    out = {"label": z["label"]}
    for k in z.files:
        if k in ("gbif_id", "label"):
            continue
        # fusion.py encodes ":" as "__" and "+" as "_plus_"; only the "image+" prefix uses "+".
        name = k.replace("__", ":")
        if name.startswith("image_plus_"):
            name = "image+" + name[len("image_plus_"):]
        out[name] = z[k]
    return out


def fig_main() -> pd.DataFrame:
    rows = []
    for setting in SETTINGS:
        lp = load_fusion_logps(setting)
        y = lp["label"]
        for key, _ in MAIN_MODELS:
            vs_img = paired_bootstrap(lp[key], lp["image"], y)
            vs_ww = paired_bootstrap(lp[key], lp["image+where_when"], y) if key != "image+where_when" else None
            rows.append({"setting": setting, "model": key,
                         "d_img": vs_img["delta_accuracy"], "lo_img": vs_img["delta_accuracy_ci95"][0],
                         "hi_img": vs_img["delta_accuracy_ci95"][1], "dnll_img": vs_img["delta_nll"],
                         "d_ww": vs_ww["delta_accuracy"] if vs_ww else np.nan,
                         "lo_ww": vs_ww["delta_accuracy_ci95"][0] if vs_ww else np.nan,
                         "hi_ww": vs_ww["delta_accuracy_ci95"][1] if vs_ww else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(PAVAN / "runs/analysis/main_bootstrap.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    labels = [lab for _, lab in MAIN_MODELS]
    ypos = np.arange(len(MAIN_MODELS))[::-1]
    for ax, (col, lo, hi, title) in zip(axes, [("d_img", "lo_img", "hi_img", "Gain over image only"),
                                               ("d_ww", "lo_ww", "hi_ww", "Gain over image + location & season")]):
        for k, setting in enumerate(SETTINGS):
            d = df[df.setting == setting].set_index("model").loc[[m for m, _ in MAIN_MODELS]]
            yy = ypos + (1 - k) * 0.22
            ax.errorbar(100 * d[col], yy, xerr=[100 * (d[col] - d[lo]), 100 * (d[hi] - d[col])], fmt="o",
                        ms=4, color=SPLIT_COLOR[setting], ecolor=SPLIT_COLOR[setting], elinewidth=1.2, capsize=0,
                        label=SPLIT_LABEL[setting])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Δ accuracy (percentage points, 95% CI)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, labels)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.55, 1.07), ncol=3)
    save(fig, "fig3_main_results")
    return df


# ----------------------------------------------------------------------------- figure 4: degraded photos
def fig_degradation(setting: str = "random") -> None:
    za = np.load(PAVAN / f"runs/fusion_corrupt/{setting}_all_test_logps.npz")
    zw = np.load(PAVAN / f"runs/fusion_corrupt/{setting}_where_when_test_logps.npz")
    y = za["label"]
    names = {"blur": "Blur", "lowres": "Low-res", "noise": "Noise", "jpeg": "JPEG", "dark": "Dark"}
    oracle_w = pd.concat([pd.read_csv(PAVAN / f"runs/fusion_corrupt/{s}_all.csv") for s in SETTINGS])
    fig = plt.figure(figsize=(COL2, 2.0))
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 1, 1, 0.25, 1.1], wspace=0.15)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, k], sharey=axes[0]) for k in range(1, 5)]
    axes.append(fig.add_subplot(gs[0, 6]))
    for ax in axes[1:5]:
        ax.tick_params(labelleft=False)
    for ax, (c, title) in zip(axes[:5], names.items()):
        curves = {"Image only": [], "+ location & season": [], "+ all context": []}
        for sev in range(4):
            cond = "none_s0" if sev == 0 else f"{c}_s{sev}"
            curves["Image only"].append((za[f"{cond}__image"].argmax(1) == y).mean())
            curves["+ location & season"].append((zw[f"{cond}__oracle"].argmax(1) == y).mean())
            curves["+ all context"].append((za[f"{cond}__oracle"].argmax(1) == y).mean())
        for (lab, vals), color, ls in zip(curves.items(), (GREY, BLUE, ORANGE), ("-", "-", "--")):
            ax.plot(range(4), 100 * np.array(vals), color=color, ls=ls, marker="o", ms=3.5, label=lab)
        ax.set_title(title, loc="left")
        ax.set_xticks(range(4), ["0", "1", "2", "3"])
        ax.set_ylim(20, 100)
        ax.set_xlabel("Severity")
    axes[0].set_ylabel("Test accuracy (%)")
    w = oracle_w[oracle_w.method == "oracle"].copy()
    w.loc[w.corruption == "none", "severity"] = 0
    per = w.groupby(["corruption", "severity"])["oracle_weight"].mean().reset_index()
    clean = per[per.corruption == "none"]["oracle_weight"].mean()
    agg = per[per.corruption != "none"].groupby("severity")["oracle_weight"].agg(["mean", "min", "max"])
    sev = np.arange(4)
    mean = np.r_[clean, agg["mean"].to_numpy()]
    lo, hi = np.r_[clean, agg["min"].to_numpy()], np.r_[clean, agg["max"].to_numpy()]
    ax = axes[5]
    ax.fill_between(sev, lo, hi, color=ORANGE, alpha=0.2, lw=0)
    ax.plot(sev, mean, color=ORANGE, marker="o", ms=3.5)
    ax.set_title("Best context weight", loc="left")
    ax.set_ylabel("Weight $w$")
    ax.set_xticks(range(4), ["0", "1", "2", "3"])
    ax.set_xlabel("Severity")
    ax.set_ylim(0, 1.05)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.45, 1.1), ncol=3)
    save(fig, f"fig4_degradation_{setting}")


# ----------------------------------------------------------------------------- figure 5: confidence bins
def fig_confidence() -> None:
    bins = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
    acc = {m: np.zeros(len(bins)) for m in ("image", "image+where_when", "image+all_plus_anomaly")}
    n = np.zeros(len(bins))
    for setting in SETTINGS:
        lp = load_fusion_logps(setting)
        y, conf = lp["label"], np.exp(lp["image"].max(1))
        for b, (lo, hi) in enumerate(bins):
            m = (conf >= lo) & (conf < hi)
            n[b] += m.sum()
            for k in acc:
                acc[k][b] += (lp[k][m].argmax(1) == y[m]).sum()
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    x = np.arange(len(bins))
    for off, (k, lab, color) in zip((-0.27, 0, 0.27), [("image", "Image only", GREY),
                                                       ("image+where_when", "+ location & season", BLUE),
                                                       ("image+all_plus_anomaly", "+ all context", ORANGE)]):
        ax.bar(x + off, 100 * acc[k] / n, width=0.25, color=color, label=lab, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x, [f"{lo:.2f}–{min(hi, 1):.2f}\nn = {int(c):,}" for (lo, hi), c in zip(bins, n)])
    ax.set_xlabel("Image-model confidence (all splits)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "fig5_confidence_bins")


# ----------------------------------------------------------------------------- figure 6: within-host wet/dry
def fig_host_auc() -> None:
    res = pd.read_csv(PAVAN / "runs/analysis/host_groups_models.csv")
    order = [("where_when", "Location & season"), ("weather", "Weather"), ("knowledge", "Epidemiological indices"),
             ("anomaly", "Weather anomaly"), ("where_when+weather", "Loc./season + weather"),
             ("where_when+anomaly", "Loc./season + anomaly"), ("where_when+all_weather", "Loc./season + all weather")]
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    ypos = np.arange(len(order))[::-1]
    for k, setting in enumerate(SETTINGS):
        d = res[res.setting == setting].set_index("features").loc[[o for o, _ in order]]
        ax.plot(d["test_auc"], ypos + (1 - k) * 0.22, "o", ms=4, color=SPLIT_COLOR[setting], label=SPLIT_LABEL[setting])
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(ypos, [lab for _, lab in order])
    ax.set_xlabel("Test ROC-AUC, wet- vs dry-weather pathogen\n(same host, context only)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.8)
    save(fig, "fig6_host_wet_dry_auc")


# ----------------------------------------------------------------------------- tables
def table_dataset() -> None:
    obs = pd.read_csv(INAT / "observations.csv")
    meta = classes()
    rules = {"grape_downy_mildew": "3-10 rule", "grape_powdery_mildew": "Gubler-Thomas", "apple_scab": "Mills"}
    lines = [r"\begin{tabular}{llllrrr}", r"\toprule",
             r"Host & Disease & Pathogen & Weather & $n$ & EU\,\% & NA\,\% \\", r"\midrule"]
    for key, m in meta.items():
        d = obs[obs.class_key == key]
        eu, na = 100 * (d.continent == "EUROPE").mean(), 100 * (d.continent == "NORTH_AMERICA").mean()
        lines.append(f"{m['host']} & {m['disease']} & \\textit{{{m['pathogen']}}} & {m['weather_type']} & "
                     f"{len(d):,} & {eu:.0f} & {na:.0f} \\\\")
    lines += [r"\midrule", f"\\multicolumn{{4}}{{l}}{{Total}} & {len(obs):,} & "
              f"{100 * (obs.continent == 'EUROPE').mean():.0f} & {100 * (obs.continent == 'NORTH_AMERICA').mean():.0f} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_dataset.tex").write_text("\n".join(lines) + "\n")


def table_main() -> None:
    show = [("image", "Image only"), ("image+where_when", "+ location \\& season"), ("image+weather", "+ weather"),
            ("image+anomaly", "+ weather anomaly"), ("image+where_when_weather", "+ loc./season + weather"),
            ("image+where_when_anomaly", "+ loc./season + anomaly"), ("image+all_plus_anomaly", "+ all context"),
            ("context:where_when", "Location \\& season only"), ("context:all_plus_anomaly", "All context only")]
    res = {s: pd.read_csv(PAVAN / "runs/fusion" / s / "results.csv") for s in SETTINGS}
    lines = [r"\begin{tabular}{l" + "rr" * 3 + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SPLIT_LABEL[s]}}}" for s in SETTINGS) + r" \\",
             " & " + " & ".join(["Acc. (\\%)", "NLL"] * 3) + r" \\", r"\midrule"]
    for key, label in show:
        cells = []
        for s in SETTINGS:
            d = res[s][res[s].model == key]
            if key.startswith("context"):
                cells += [f"{100 * d.accuracy.mean():.1f}", f"{d.nll.mean():.3f}"]
            else:
                cells += [f"{100 * d.accuracy.mean():.1f}\\,$\\pm$\\,{100 * d.accuracy.std():.1f}",
                          f"{d.nll.mean():.3f}"]
        if key == "context:where_when":
            lines.append(r"\midrule")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_main.tex").write_text("\n".join(lines) + "\n")


def table_degradation() -> None:
    ci = pd.read_csv(PAVAN / "runs/fusion_corrupt/bootstrap_ci.csv")
    names = {"blur": "Blur", "lowres": "Low resolution", "noise": "Sensor noise", "jpeg": "JPEG", "dark": "Under-exposure", "none": "Clean"}
    lines = [r"\begin{tabular}{l" + "rr" * 3 + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SPLIT_LABEL[s]}}}" for s in SETTINGS) + r" \\",
             " & " + " & ".join(["Loc./season", "Weather beyond"] * 3) + r" \\", r"\midrule"]
    for c in ("none", "blur", "lowres", "noise", "jpeg", "dark"):
        sev = 0 if c == "none" else 3
        cells = []
        for s in SETTINGS:
            for comp in ("location_gain", "weather_beyond_location"):
                r = ci[(ci.setting == s) & (ci.corruption == c) & (ci.severity == sev) & (ci.comparison == comp)].iloc[0]
                star = "$^{*}$" if (r.ci_lo > 0 or r.ci_hi < 0) else ""
                cells.append(f"{100 * r.delta_acc:+.1f}{star}")
        lines.append(f"{names[c]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_degradation.tex").write_text("\n".join(lines) + "\n")


def table_e2e() -> None:
    variants = [("image_only_concat", "Image only (same recipe)"), ("where_when_concat", "+ location \\& season"),
                ("weather+knowledge_concat", "+ weather + indices"),
                ("weather+knowledge+where_when_concat", "+ all context (concat)"),
                ("weather+knowledge+where_when_gated", "+ all context (reliability-gated)")]
    lines = [r"\begin{tabular}{l" + "r" * 3 + "}", r"\toprule",
             " & " + " & ".join(SPLIT_LABEL[s] for s in SETTINGS) + r" \\", r"\midrule"]
    for key, label in variants:
        cells = []
        for s in SETTINGS:
            accs = [json.loads(f.read_text())["test"]["accuracy"]
                    for f in sorted(PAVAN.glob(f"runs/mm_{s}_{key}_seed*/metrics.json"))]
            if accs:
                sd = f"\\,$\\pm$\\,{100 * np.std(accs, ddof=1):.1f}" if len(accs) > 1 else ""
                cells.append(f"{100 * np.mean(accs):.1f}{sd} ({len(accs)})")
            else:
                cells.append("--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_e2e.tex").write_text("\n".join(lines) + "\n")


def table_host_descriptive() -> None:
    d = pd.read_csv(PAVAN / "runs/analysis/host_groups_descriptive.csv")
    names = {"precip_14d": "Precipitation (mm)", "rain_days_14d": "Rain days", "wet_hours_14d": "Wet hours",
             "longest_wet_spell_14d": "Longest wet spell (h)", "vpd_mean_14d": "VPD (kPa)",
             "rh_mean_14d": "Rel. humidity (\\%)", "t_mean_14d": "Temperature ($^\\circ$C)"}
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Host & Variable (14 days) & Median wet & Median dry & $r$ & $p$ \\", r"\midrule"]
    for host in HOSTS:
        for var, lab in names.items():
            r = d[(d.host == host) & (d.variable == var)].iloc[0]
            p = "$<$0.001" if r.p_value < 0.001 else f"{r.p_value:.3f}"
            first = host.capitalize() if var == "precip_14d" else ""
            lines.append(f"{first} & {lab} & {r.median_wet:.2f} & {r.median_dry:.2f} & {r.rank_biserial:+.2f} & {p} \\\\")
        if host != "rose":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_host_descriptive.tex").write_text("\n".join(lines) + "\n")


def table_knowledge_fusion() -> None:
    k = pd.read_csv(PAVAN / "runs/analysis/knowledge_fusion.csv")
    k = k[k.scope == "host_groups"]
    lines = [r"\begin{tabular}{llrrrl}", r"\toprule",
             r"Split & Condition & Image & + loc./season & + knowledge weather & $\Delta$ [95\% CI] \\", r"\midrule"]
    for s in SETTINGS:
        for cond in ("none_s0", "blur_s3", "lowres_s3", "noise_s3", "jpeg_s3", "dark_s3"):
            r = k[(k.setting == s) & (k.condition == cond)].iloc[0]
            lab = "clean" if cond == "none_s0" else cond.replace("_s3", " (3)")
            lines.append(f"{s if cond == 'none_s0' else ''} & {lab} & {100 * r.image:.1f} & "
                         f"{100 * r['image+where_when']:.1f} & {100 * r['image+where_when+knowledge_weather']:.1f} & "
                         f"{100 * r.delta_knowledge:+.1f} [{100 * r.ci_lo:+.1f}, {100 * r.ci_hi:+.1f}] \\\\")
        if s != "spatial":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_knowledge_fusion.tex").write_text("\n".join(lines) + "\n")


def table_single_region() -> None:
    path = PAVAN / "runs/analysis/single_region/degraded.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    res = pd.read_csv(PAVAN / "runs/analysis/single_region/results.csv")
    cols = [(r, s) for r in ("EUROPE", "NORTH_AMERICA") for s in SETTINGS]
    region_label = {"EUROPE": "Europe", "NORTH_AMERICA": "North America"}
    split_short = {"random": "Rand.", "temporal": "Temp.", "spatial": "Spat."}
    conds = [("none", 0, "Clean"), ("blur", 2, "Blur (2)"), ("blur", 3, "Blur (3)"), ("lowres", 2, "Low res. (2)"),
             ("lowres", 3, "Low res. (3)"), ("noise", 3, "Noise (3)"), ("jpeg", 3, "JPEG (3)"), ("dark", 3, "Under-exp. (3)")]
    lines = [r"\begin{tabular}{l" + "r" * 6 + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{region_label[r]}}}" for r in ("EUROPE", "NORTH_AMERICA")) + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             " & " + " & ".join(split_short[s] for _, s in cols) + r" \\", r"\midrule"]
    img = res[res.model == "image"].groupby(["region", "setting"]).accuracy.mean()
    lines.append(r"Image only, clean (\%) & " + " & ".join(f"{100 * img[c]:.1f}" for c in cols) + r" \\")
    for key, title in (("gain_loc", "Gain from location \\& season (pp)"),
                       ("weather_beyond", "Weather beyond location \\& season (pp)")):
        lines += [r"\midrule", f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\"]
        for c, sev, lab in conds:
            cells = []
            for r, s in cols:
                row = d[(d.region == r) & (d.setting == s) & (d.corruption == c) & (d.severity == sev)].iloc[0]
                star = "$^{*}$" if (row[f"{key}_lo"] > 0 or row[f"{key}_hi"] < 0) else ""
                cells.append(f"{100 * row[key]:+.1f}{star}")
            lines.append(f"\\quad {lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_single_region.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    table_single_region()
    fig_map()
    fig_weather_wet_dry()
    fig_main()
    for s in SETTINGS:
        fig_degradation(s)
    fig_confidence()
    fig_host_auc()
    table_dataset()
    table_main()
    table_degradation()
    table_e2e()
    table_host_descriptive()
    table_knowledge_fusion()
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
