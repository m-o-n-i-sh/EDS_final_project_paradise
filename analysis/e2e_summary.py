"""Summary of the end-to-end runs (train_multimodal.py) across splits and seeds.

Paired per-seed accuracy differences to the image-only twin, test-time branch ablations, and
reliability-gate statistics (means, correlations with measured reliability signals).

Output: runs/analysis/e2e_summary.json

Usage (from the repository root):
    python analysis/e2e_summary.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

PAVAN = Path(__file__).resolve().parents[1]


def main():
    runs = {}
    for f in sorted(PAVAN.glob("runs/mm_*_seed*/metrics.json")):
        s, branches, fusion, seed = re.match(r"mm_(\w+?)_(.+)_(concat|gated)_seed(\d)", f.parent.name).groups()
        runs[(s, f"{branches}_{fusion}", int(seed))] = json.loads(f.read_text())
    out = {"n_runs": len(runs), "delta_vs_image_only_pp": {}, "ablation_pp": {}, "gates": {}}
    for s in ("random", "temporal", "spatial"):
        for v in sorted({k[1] for k in runs if k[0] == s and k[1] != "image_only_concat"}):
            d = [100 * (runs[(s, v, k)]["test"]["accuracy"] - runs[(s, "image_only_concat", k)]["test"]["accuracy"])
                 for k in range(3) if (s, v, k) in runs]
            out["delta_vs_image_only_pp"][f"{s}/{v}"] = {"per_seed": d, "mean": float(np.mean(d)),
                                                        "min": float(min(d)), "max": float(max(d))}
    abl_all, abl_gated, gate_means, corrs = [], [], [], []
    for (s, v, k), m in runs.items():
        for name, a in m.get("test_time_ablation", {}).items():
            diff = 100 * (a["accuracy"] - m["test"]["accuracy"])
            abl_all.append(diff)
            if v.endswith("gated"):
                abl_gated.append(diff)
        for g, st in m.get("gates", {}).items():
            gate_means.append(st["mean"])
            corrs += [{"run": f"{s}/seed{k}", "gate": g, "signal": sig, "r": r}
                      for sig, r in st["corr_with_reliability"].items()]
    absr = np.abs([c["r"] for c in corrs])
    out["ablation_pp"] = {"all_context_models_abs_max": float(np.max(np.abs(abl_all))),
                          "gated_abs_max": float(np.max(np.abs(abl_gated)))}
    out["gates"] = {"mean_min": float(min(gate_means)), "mean_max": float(max(gate_means)),
                    "n_correlations": len(corrs), "abs_r_max": float(absr.max()),
                    "n_abs_r_gt_0.1": int((absr > 0.1).sum()),
                    "largest": sorted(corrs, key=lambda c: -abs(c["r"]))[:6]}
    (PAVAN / "runs/analysis").mkdir(parents=True, exist_ok=True)
    (PAVAN / "runs/analysis/e2e_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "delta_vs_image_only_pp"}, indent=1))
    for k, v in out["delta_vs_image_only_pp"].items():
        print(f"{k:55s} mean {v['mean']:+.2f}  range [{v['min']:+.2f}, {v['max']:+.2f}]")


if __name__ == "__main__":
    main()
