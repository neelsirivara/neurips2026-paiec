"""CONFIRM2, reported beyond the plan (exploratory): per-benchmark and leave-one-benchmark-out means of the full layer's
ALC difference on SKIP-INV and SKIP-A.  Reads the stored per-unit Brier files only.

    python -I confirm2_extra.py  ->  experiments/results/review1201/confirm2_extra.json
"""
import json
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "review1201"
AUX = HERE.parents[3] / "_downloads" / "measurement_db_payload" / "round4_cache" / "aux.pkl"
W = np.array([0.1, 0.2, 0.2, 0.2, 0.2, 0.1])

with open(AUX, "rb") as fh:
    dirs = pickle.load(fh)["dirs"]
res = {}
for scen in ("SKIP-INV", "SKIP-A"):
    b = np.load(OUT / f"confirm2_{scen}_base.npz")
    c = np.load(OUT / f"confirm2_{scen}_comb.npz")
    d = (c["br"] - b["br"]) @ W
    names = np.array([dirs[int(x)] for x in b["unit_bench"]])
    per = {n: {"mean": float(d[names == n].mean()), "n_units": int((names == n).sum())} for n in sorted(set(names))}
    loo = {n: float(d[names != n].mean()) for n in per}
    top = max(loo, key=loo.get)
    res[scen] = {"per_bench": per if scen == "SKIP-INV" else None, "loo_min": min(loo.values()), "loo_max": max(loo.values()),
                 "top": top, "top_mean": per[top]["mean"], "top_units": per[top]["n_units"], "n_units": int(len(d)),
                 "n_bench_negative": int(sum(v["mean"] < 0 for v in per.values())), "n_bench": len(per)}
import sys
sys.path.insert(0, str(HERE))
from confirm2_report import cluster_boot  # noqa: E402
for scen in ("SKIP-A", "SKIP-INV"):
    k = np.load(OUT / f"confirm2_{scen}_ker.npz")
    c_ = np.load(OUT / f"confirm2_{scen}_cat.npz")
    res[scen]["kernel_minus_categories"] = cluster_boot((k["br"] - c_["br"]) @ W, k["unit_bench"])
(OUT / "confirm2_extra.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
