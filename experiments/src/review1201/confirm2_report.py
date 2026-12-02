"""CONFIRM2 analysis (plan: experiments/results/review1201/CONFIRM2_PLAN.md).

    python -I confirm2_report.py   ->  experiments/results/review1201/confirm2.json

Per scenario and arm: ALC and per-budget Brier means; arm minus base per unit, cluster bootstrap over benchmarks
(2,000 resamples, RandomState(0); xpair_sim.cluster_boot logic), for ALC and each budget; the gate on SKIP-A.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "review1201"
ALC_W = np.array([0.1, 0.2, 0.2, 0.2, 0.2, 0.1])
BUDGETS = (0, 1, 3, 7, 15, 31)


def cluster_boot(diff, clusters, seed=0, n_boot=2000):
    uniq, inv = np.unique(clusters, return_inverse=True)
    S_ = np.bincount(inv, weights=diff)
    N = np.bincount(inv).astype(float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(uniq), size=(n_boot, len(uniq)))
    stats = np.sort(S_[idx].sum(axis=1) / N[idx].sum(axis=1))
    lo, hi = float(stats[int(0.025 * n_boot)]), float(stats[int(0.975 * n_boot) - 1])
    return {"mean": float(diff.mean()), "ci_lo": lo, "ci_hi": hi, "n_units": int(len(diff)),
            "n_clusters": int(len(uniq))}


def main():
    res = {"plan_sha256": (OUT / "CONFIRM2_PLAN.sha256").read_text(encoding="utf-8").split()[0]
           if (OUT / "CONFIRM2_PLAN.sha256").exists() else None, "scenarios": {}}
    for scen in ("SKIP-A", "SKIP-INV"):
        arms = {}
        for a in ("base", "cat", "ker", "comb"):
            p = OUT / f"confirm2_{scen}_{a}.npz"
            if p.exists():
                arms[a] = np.load(p)
        if "base" not in arms:
            continue
        b = arms["base"]
        cl = b["unit_bench"]
        rec = {"n_units": int(len(cl)), "n_bench": int(len(np.unique(cl))),
               "arms": {}, "base_alc": float((b["br"] @ ALC_W).mean()),
               "base_brier": [float(x) for x in b["br"].mean(0)]}
        for a, z in arms.items():
            if a == "base":
                continue
            assert np.array_equal(z["unit_bench"], cl) and np.array_equal(z["units"], b["units"]), "identical draws"
            d = z["br"] - b["br"]
            rec["arms"][a] = {"alc": float((z["br"] @ ALC_W).mean()),
                              "alc_minus_base": cluster_boot(d @ ALC_W, cl),
                              "brier_minus_base": {str(n): cluster_boot(d[:, i], cl) for i, n in enumerate(BUDGETS)}}
        res["scenarios"][scen] = rec
    if "comb" in res["scenarios"].get("SKIP-A", {}).get("arms", {}):
        r = res["scenarios"]["SKIP-A"]["arms"]["comb"]["alc_minus_base"]
        res["gate"] = {"SKIP-A_combined_ci_below_0": bool(r["ci_hi"] < 0)}
    (OUT / "confirm2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for scen, rec in res["scenarios"].items():
        print(f"{scen}: units {rec['n_units']}, benchmarks {rec['n_bench']}, base ALC {rec['base_alc']:.4f}")
        for a, r in rec["arms"].items():
            x = r["alc_minus_base"]
            pb = " ".join(f"{r['brier_minus_base'][str(n)]['mean']:+.4f}" for n in BUDGETS)
            print(f"   {a:5s} ALC {r['alc']:.4f} diff {x['mean']:+.4f} [{x['ci_lo']:+.4f}, {x['ci_hi']:+.4f}]  per budget {pb}")
    print("gate:", res.get("gate"))


if __name__ == "__main__":
    main()
