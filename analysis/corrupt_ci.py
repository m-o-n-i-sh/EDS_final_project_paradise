"""Paired-bootstrap confidence intervals for the degraded-photo experiment.

Reads runs/fusion_corrupt/<setting>_<context>_test_logps.npz (written by fusion_corrupt.py) for
the "where_when" and "all" context sets and reports, per setting x corruption x severity:
    context gain      oracle-fused (all context) vs image only
    location gain     oracle-fused (where_when)  vs image only
    weather beyond    oracle-fused (all) vs oracle-fused (where_when)
Output: runs/fusion_corrupt/bootstrap_ci.csv

Usage (from the repository root):
    python analysis/corrupt_ci.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion import paired_bootstrap  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "runs" / "fusion_corrupt"


def main() -> None:
    rows = []
    for setting in ("random", "temporal", "spatial"):
        za = np.load(OUT / f"{setting}_all_test_logps.npz")
        zw = np.load(OUT / f"{setting}_where_when_test_logps.npz")
        assert (za["gbif_id"] == zw["gbif_id"]).all()
        y = za["label"]
        conditions = sorted({k.split("__")[0] for k in za.files if "__" in k})
        for cond in conditions:
            img, all_, ww = za[f"{cond}__image"], za[f"{cond}__oracle"], zw[f"{cond}__oracle"]
            corruption, sev = cond.rsplit("_s", 1)
            for name, a, b in (("context_gain", all_, img), ("location_gain", ww, img), ("weather_beyond_location", all_, ww)):
                r = paired_bootstrap(a, b, y)
                rows.append({"setting": setting, "corruption": corruption, "severity": int(sev), "comparison": name,
                             "delta_acc": r["delta_accuracy"], "ci_lo": r["delta_accuracy_ci95"][0],
                             "ci_hi": r["delta_accuracy_ci95"][1], "delta_nll": r["delta_nll"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bootstrap_ci.csv", index=False)
    sig = lambda d: "*" if (d["ci_lo"] > 0) or (d["ci_hi"] < 0) else ""
    df["sig"] = df.apply(sig, axis=1)
    pd.set_option("display.width", 220)
    view = df[df.severity.isin([0, 3])].copy()
    view["cell"] = view.apply(lambda d: f"{100 * d.delta_acc:+.1f} [{100 * d.ci_lo:+.1f},{100 * d.ci_hi:+.1f}]{d.sig}", axis=1)
    print(view.pivot_table(index=["comparison", "corruption", "severity"], columns="setting", values="cell", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
