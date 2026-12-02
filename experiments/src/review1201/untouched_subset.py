"""Review of Dec 1 (P5): which confirmation benchmarks had informed the item layer's design, and the post hoc
confirmation contrast on the benchmarks that had not.

    python -I untouched_subset.py

Reads only stored files (no simulation):
  results/prior_fit.json                       cv.folds: the five benchmark folds (lists of directory names)
  _downloads/measurement_db_payload/round4_cache/aux.pkl   frame directory list (unit_bench index -> name)
  results/deep_dive/items/items_manifest.json  INV and AS benchmark lists of the item studies
  results/w2_items/diag_ceiling.json, diag_cheap.json   the two design diagnostics (benchmarks they used)
  results/w2_items/confirm.json                the recorded confirmation statistics
  results/w2_items/confirm_{INV,A,SPARSE}_unit_alc.npz      per-unit ALC: base and the selected combined arm
  results/w2_items/confirm_expl_{INV,A}_unit_alc.npz        per-unit ALC: base and the other grid settings
Writes results/review1201/untouched_subset.json.

The contrast and bootstrap are those of the pre-registered confirmation (xpair_sim.cluster_boot: per-unit ALC
difference, mean over units, 95% percentile bootstrap over benchmarks, 2,000 resamples, RandomState(0)),
restricted to units whose benchmark was used by neither diagnostic.  This is a post hoc subset analysis.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIEC = HERE.parents[2]
RES = PAIEC / "experiments" / "results"
W2 = RES / "w2_items"
OUT = RES / "review1201"
AUX = PAIEC.parent / "_downloads" / "measurement_db_payload" / "round4_cache" / "aux.pkl"

SEL = "F0.5s1+K1q2"     # the selected (combined) setting
CAT = "F0.5s1"          # its category part alone
KER = "K1q2"            # its kernel part alone
CONFIRM_FOLDS = (2, 3, 4)
N_BOOT = 2000


def cluster_boot(diff, clusters, seed=0, n_boot=N_BOOT):
    """Verbatim logic of experiments/src/xpair_sim.py cluster_boot (lines 593-602)."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    S_ = np.bincount(inv, weights=diff)
    N = np.bincount(inv).astype(float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(uniq), size=(n_boot, len(uniq)))
    stats = np.sort(S_[idx].sum(axis=1) / N[idx].sum(axis=1))
    lo, hi = float(stats[int(0.025 * n_boot)]), float(stats[int(0.975 * n_boot) - 1])
    return {"mean": float(diff.mean()), "ci_lo": lo, "ci_hi": hi, "n_units": int(len(diff)),
            "n_clusters": int(len(uniq)), "significant": bool(hi < 0 or lo > 0)}


def main():
    folds = [sorted(f) for f in json.loads((RES / "prior_fit.json").read_text(encoding="utf-8"))["cv"]["folds"]]
    fold_of = {d: i for i, f in enumerate(folds) for d in f}
    with open(AUX, "rb") as fh:
        dirs = pickle.load(fh)["dirs"]
    man = json.loads((RES / "deep_dive" / "items" / "items_manifest.json").read_text(encoding="utf-8"))
    inv_dirs = set(man["inv_dirs"])
    diag_c = set(json.loads((W2 / "diag_ceiling.json").read_text(encoding="utf-8"))["per_bench"])
    diag_h = set(json.loads((W2 / "diag_cheap.json").read_text(encoding="utf-8"))["per_bench"])
    diag = diag_c | diag_h
    confirm = json.loads((W2 / "confirm.json").read_text(encoding="utf-8"))

    out = {"note": "post hoc subset of the stored confirmation units; no simulation was run",
           "diag_ceiling_n_bench": len(diag_c), "diag_cheap_n_bench": len(diag_h),
           "diag_sets_equal": diag_c == diag_h, "diag_n_bench": len(diag),
           "diag_in_inv": len(diag & inv_dirs), "diag_folds": {}, "scenarios": {}}
    for d in sorted(diag):
        out["diag_folds"][d] = fold_of.get(d)

    checks = []
    for scen in ("INV", "A", "SPARSE"):
        z = np.load(W2 / f"confirm_{scen}_unit_alc.npz")
        base, sel, ub = z["base"], z[SEL], z["unit_bench"]
        arms = {"combined": sel}
        if scen in ("INV", "A"):
            ze = np.load(W2 / f"confirm_expl_{scen}_unit_alc.npz")
            same_units = bool(np.array_equal(ze["unit_bench"], ub)) and bool(np.array_equal(ze["base"], base))
            checks.append((f"{scen}: exploratory arms on the same units and base as the confirmation", same_units))
            arms["category_only"] = ze[CAT]
            arms["kernel_only"] = ze[KER]
        names = [dirs[int(b)] for b in ub]
        bench_names = sorted(set(names))
        in_confirm = all(fold_of.get(n) in CONFIRM_FOLDS for n in bench_names)
        checks.append((f"{scen}: every unit benchmark is in folds 2-4", in_confirm))
        touched = np.array([n in diag for n in names])
        rec = {"n_bench": len(bench_names), "n_units": int(len(ub)),
               "bench_touched": sorted(set(n for n in bench_names if n in diag)),
               "bench_untouched": sorted(set(n for n in bench_names if n not in diag)),
               "full": {}, "untouched": {}, "touched": {}}
        rec["n_bench_touched"] = len(rec["bench_touched"])
        rec["n_bench_untouched"] = len(rec["bench_untouched"])
        for arm, a in arms.items():
            rec["full"][arm] = cluster_boot(a - base, ub)
            m = ~touched
            if m.any():
                rec["untouched"][arm] = cluster_boot(a[m] - base[m], ub[m])
            if touched.any():
                rec["touched"][arm] = cluster_boot(a[touched] - base[touched], ub[touched])
        # the full-set combined contrast must reproduce the recorded confirmation exactly
        rc = confirm["scenarios"][scen]["variants"][SEL]["minus_m050"]
        mine = rec["full"]["combined"]
        ok = all(abs(mine[k] - rc[k]) < 1e-12 for k in ("mean", "ci_lo", "ci_hi"))
        checks.append((f"{scen}: full-set combined contrast reproduces confirm.json", ok))
        out["scenarios"][scen] = rec
    # added after the independent check (2026-12-02): per-benchmark means and leave-one-benchmark-out means of the
    # combined contrast on the untouched INV/SPARSE benchmarks, and why the diagnostics skipped those benchmarks
    for scen in ("INV", "SPARSE"):
        z = np.load(W2 / f"confirm_{scen}_unit_alc.npz")
        d_all = z[SEL] - z["base"]
        names = np.array([dirs[int(b)] for b in z["unit_bench"]])
        unt = out["scenarios"][scen]["bench_untouched"]
        per, loo = {}, {}
        m_unt = np.isin(names, unt)
        for b in unt:
            mb = names == b
            per[b] = {"mean": float(d_all[mb].mean()), "n_units": int(mb.sum())}
            keep = m_unt & ~mb
            loo[b] = float(d_all[keep].mean())
        out["scenarios"][scen]["untouched_per_bench"] = per
        out["scenarios"][scen]["untouched_leave_one_out_mean"] = loo
    fr = np.load(AUX.parent / "frame.npz")
    cnt = np.bincount(fr["row_item"], minlength=len(fr["item_dir"]))
    item_dir = fr["item_dir"]
    resp = {}
    for b in out["scenarios"]["INV"]["bench_untouched"]:
        bi = dirs.index(b)
        c = cnt[item_dir == bi]
        resp[b] = {"n_items": int(len(c)), "max_rows_per_item": int(c.max()), "median_rows_per_item": float(np.median(c)),
                   "n_items_ge5": int((c >= 5).sum())}
    out["untouched_inv_item_response_counts"] = resp
    checks.append(("every untouched INV benchmark has fewer than 30 items with >= 5 release rows (the diagnostics' filter)",
                   all(v["n_items_ge5"] < 30 for v in resp.values())))
    out["checks"] = [{"check": c, "ok": bool(v)} for c, v in checks]
    out["all_checks_ok"] = all(v for _, v in checks)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "untouched_subset.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for c, v in checks:
        print(("OK   " if v else "FAIL ") + c)
    for scen, rec in out["scenarios"].items():
        print(f"{scen}: {rec['n_bench']} benchmarks, {rec['n_bench_touched']} used by the diagnostics, "
              f"{rec['n_bench_untouched']} untouched")
        for part in ("full", "untouched", "touched"):
            for arm, r in rec[part].items():
                print(f"   {part:9s} {arm:14s} {r['mean']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] "
                      f"units {r['n_units']} bench {r['n_clusters']}")
    return 0 if out["all_checks_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
