"""CONFIRM2 run (plan: experiments/results/review1201/CONFIRM2_PLAN.md).

    python -I confirm2.py SKIP-A        # primary
    python -I confirm2.py SKIP-INV      # secondary

Four arms on identical draws with the shipped fresh-first acquisition; per-unit Brier (n_units x 6) per arm, written
as each arm finishes; finished arms are skipped (resumable).  Single-threaded (w2_common sets the BLAS threads to 1).
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "w2_items"))
from w2_sim import World, eval_w2, X  # noqa: E402
import numpy as np  # noqa: E402

OUT = HERE.parents[1] / "results" / "review1201"
CONFIRM_FOLDS = (2, 3, 4)
ARMS = {"base": {}, "cat": {"tau_f": 0.5, "share": 1.0}, "ker": {"tau_k": 1.0, "q": 2},
        "comb": {"tau_f": 0.5, "share": 1.0, "tau_k": 1.0, "q": 2}}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def main():
    scen = sys.argv[1]
    us = json.loads((OUT / "untouched_subset.json").read_text(encoding="utf-8"))
    key = {"SKIP-A": "A", "SKIP-INV": "INV"}[scen]
    keep = set(us["scenarios"][key]["bench_untouched"])
    todo = [a for a in ARMS if not (OUT / f"confirm2_{scen}_{a}.npz").exists()]
    if not todo:
        log("all arms done")
        return
    W = World(with_grams=True)
    F = W.F
    fl = [[d for d in f if d in keep] if i in CONFIRM_FOLDS else [] for i, f in enumerate(W.folds)]
    assert set(d for f in fl for d in f) == keep, "every listed benchmark must be on folds 2-4"
    ts = [t for t in X.make_testsets(F, fl, "A", R=300, seed=0) if t["pairs"]]
    S = X.Streams(F, ts, policy="fresh")
    benches = sorted(set(F.dirs[int(b)] for b in S.unit_bench))
    log(f"[{scen}] test sets {len(ts)}, units {S.n_units}, benchmarks {len(benches)}, fresh-first skips {S.n_fresh_skips}")
    meta = {"scenario": scen, "n_testsets": len(ts), "n_units": int(S.n_units), "benchmarks": benches,
            "n_fresh_skips": int(S.n_fresh_skips)}
    (OUT / f"confirm2_{scen}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for a in todo:
        t0 = time.time()
        s = ARMS[a]
        br = eval_w2(W, S, ts, tau_f=s.get("tau_f", 0.0), share=s.get("share", 0.5), tau_k=s.get("tau_k", 0.0),
                     q=s.get("q", 8))
        tmp = OUT / f"confirm2_{scen}_{a}.tmp.npz"
        np.savez(tmp, br=br, unit_bench=S.unit_bench, unit_fold=S.unit_fold, units=S.units)
        os.replace(tmp, OUT / f"confirm2_{scen}_{a}.npz")
        log(f"  {a}: mean Brier per budget {np.round(br.mean(0), 4)} ({time.time() - t0:.0f}s)")
    log("done")


if __name__ == "__main__":
    main()
