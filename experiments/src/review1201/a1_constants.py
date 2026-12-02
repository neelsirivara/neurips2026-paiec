"""A1: the per-pair fallback's two testbed-set constants, re-derived on the training release only.

    python -I a1_constants.py alpha   # prior strength alpha_0 in {1, 2, 4, 8} (the original grid), closed form
    python -I a1_constants.py gate    # LOO gate multiplier in {0, 1, 2} (the original grid), full per-pair model
    -> experiments/results/review1201/a1_alpha.json, a1_gate.json

Data: the round-4 frame of the training release (frame.npz, aux.pkl; benchmarks of all folds; no testbed data).
Pairs with at least 80 items, each pair's first 100 items (as the simulator's configuration A), split 50/50 and
acquired in random order by xpair_sim.pair_split; budgets 0, 1, 3, 7, 15, 31; ALC weights of Eq. 1.  Prior: the
selected submission's (subject terms off, intercept -0.5, hand-set item terms).  The constants are hand-set (nothing
is fitted), so every pair is a held-out evaluation; CIs are cluster bootstraps over benchmarks (2,000, RandomState(0)).

alpha: the closed-form shrinkage rule of the fallback (model.predict_components' pair path), every eligible pair.
gate: model_w2.predict_components 'full' (TF-IDF kNN + ridge, LOO-gated) with LOO_SE_MULT in {0, 1, 2}, alpha_0 = 4,
    on a seeded sample of at most 8 pairs per benchmark.  Item text: the extracted text of w2_items_all.jsonl
    (lower-cased content, first 1,500 + last 500 characters) and item_features; the item length cue uses the extracted
    text's length.  Criterion for both: the lowest mean ALC (the criterion of the original choice); the paired
    differences to the submitted value are reported with CIs.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC))
OUT = HERE.parents[1] / "results" / "review1201"
CACHE = HERE.parents[3] / "_downloads" / "measurement_db_payload" / "round4_cache"
W = np.array([0.1, 0.2, 0.2, 0.2, 0.2, 0.1])
BUDGETS = (0, 1, 3, 7, 15, 31)
CAP_ITEMS = 100


def cluster_boot(diff, clusters, seed=0, n_boot=2000):
    uniq, inv = np.unique(clusters, return_inverse=True)
    S_ = np.bincount(inv, weights=diff)
    N = np.bincount(inv).astype(float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(uniq), size=(n_boot, len(uniq)))
    stats = np.sort(S_[idx].sum(axis=1) / N[idx].sum(axis=1))
    return {"mean": float(diff.mean()), "ci_lo": float(stats[int(0.025 * n_boot)]),
            "ci_hi": float(stats[int(0.975 * n_boot) - 1]), "n_units": int(len(diff)), "n_clusters": int(len(uniq))}


def sig(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def frame():
    fr = np.load(CACHE / "frame.npz")
    with open(CACHE / "aux.pkl", "rb") as fh:
        dirs = pickle.load(fh)["dirs"]
    return fr, dirs


def split(fr, p):
    """xpair_sim.pair_split (same seeds), reimplemented without loading the simulator."""
    a = int(fr["pair_start"][p])
    n_used = int(min(fr["pair_start"][p + 1] - a, CAP_ITEMS))
    rows = np.arange(a, a + n_used)
    rng = np.random.RandomState((p * 7919 + n_used) % (2 ** 31 - 1))
    perm = rng.permutation(n_used)
    half = n_used // 2
    acq, ev = rows[perm[:half]], rows[perm[half:]]
    return acq[rng.permutation(half)], ev


def eligible_pairs(fr):
    n = np.diff(fr["pair_start"])
    return np.where(n >= 80)[0]


def cmd_alpha():
    import model_w2 as M
    fr, dirs = frame()
    pairs = eligible_pairs(fr)
    zs = M.PRIOR_INTERCEPT          # subject part of the selected prior (SUBJECT_SHRINK = 0)
    cap = M.PRIOR_LOGIT_CAP
    y_all, zi_all = fr["row_y"], fr["item_zi"][fr["row_item"]]
    grid = (1.0, 2.0, 4.0, 8.0)
    alc = {a: np.zeros(len(pairs)) for a in grid}
    for u, p in enumerate(pairs):
        order, ev = split(fr, p)
        order = order[:31]
        yev, ziev = y_all[ev], zi_all[ev]
        for a in grid:
            br = np.zeros(6)
            for i, n in enumerate(BUDGETS):
                if n == 0:
                    pr = sig(np.clip(zs + ziev, -cap, cap))
                else:
                    got = order[:n]
                    k = float(np.sum(y_all[got] >= 0.5))
                    mz = float(np.mean(zi_all[got]))
                    rate = sig(np.clip(zs + mz, -cap, cap))
                    pr = sig(logit((a * rate + k) / (a + n)) + ziev - mz)
                pr = np.clip(pr, M.CLIP_LO, M.CLIP_HI)
                br[i] = np.mean((pr - yev) ** 2)
            alc[a][u] = br @ W
    cl = fr["pair_dir"][pairs]
    best = min(grid, key=lambda a: alc[a].mean())
    res = {"n_pairs": int(len(pairs)), "n_bench": int(len(np.unique(cl))), "grid": list(grid),
           "alc": {f"{a:g}": float(alc[a].mean()) for a in grid}, "selected": best, "submitted": M.ALPHA0,
           "minus_submitted": {f"{a:g}": cluster_boot(alc[a] - alc[M.ALPHA0], cl) for a in grid if a != M.ALPHA0}}
    (OUT / "a1_alpha.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def cmd_gate():
    import model_w2 as M
    fr, dirs = frame()
    pairs = eligible_pairs(fr)
    rng = np.random.RandomState(20261202)
    pd_ = fr["pair_dir"][pairs]
    sample = []
    for b in np.unique(pd_):
        c = pairs[pd_ == b]
        sample += sorted(int(x) for x in (c if len(c) <= 8 else rng.choice(c, 8, replace=False)))
    need = set()
    for p in sample:
        order, ev = split(fr, p)
        need.update(int(i) for i in fr["row_item"][np.concatenate([order[:31], ev])])
    text = {}
    with open(CACHE / "w2_items_all.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["idx"] in need:
                text[r["idx"]] = (r["dir"], r["text"], r["features"])
    missing = len(need - set(text))
    grid = (0.0, 1.0, 2.0)
    alc_full = {m: [] for m in grid}
    alc_shrink = []
    cl = []
    t0 = time.time()
    for u, p in enumerate(sample):
        order, ev = split(fr, p)
        order = order[:31]
        subj = {"normalized_name": f"pair{p}"}
        def item(row):
            d, t, f = text.get(int(fr["row_item"][row]), (dirs[int(fr["pair_dir"][p])], "", ""))
            return {"benchmark_id": d, "item_content": t, "item_features": f, "interactors": ""}
        acq_items = [item(r) for r in order]
        ev_items = [item(r) for r in ev]
        yev = fr["row_y"][ev]
        br_s = np.zeros(6)
        br_f = {m: np.zeros(6) for m in grid}
        for i, n in enumerate(BUDGETS):
            lab = [[[subj, acq_items[j]], int(fr["row_y"][order[j]] >= 0.5)] for j in range(n)]
            for m in grid:
                M.LOO_SE_MULT = m
                M._SET_CACHE.clear()
                ps = [M.predict_components([subj, it], lab) for it in ev_items]
                br_f[m][i] = np.mean((np.array([x["full"] for x in ps]) - yev) ** 2)
                if m == grid[0]:
                    br_s[i] = np.mean((np.clip(np.array([x["pair"] for x in ps]), M.CLIP_LO, M.CLIP_HI) - yev) ** 2)
        for m in grid:
            alc_full[m].append(br_f[m] @ W)
        alc_shrink.append(br_s @ W)
        cl.append(int(fr["pair_dir"][p]))
        if u % 100 == 0:
            print(f"{u}/{len(sample)} pairs ({time.time() - t0:.0f}s)", flush=True)
    M.LOO_SE_MULT = 2.0
    cl = np.array(cl)
    A = {m: np.array(v) for m, v in alc_full.items()}
    S = np.array(alc_shrink)
    best = min(grid, key=lambda m: A[m].mean())
    res = {"n_pairs": len(sample), "n_bench": int(len(np.unique(cl))), "items_without_text": missing, "grid": list(grid),
           "alc_full": {f"{m:g}": float(A[m].mean()) for m in grid}, "alc_shrinkage": float(S.mean()),
           "selected": best, "submitted": 2.0,
           "minus_submitted": {f"{m:g}": cluster_boot(A[m] - A[2.0], cl) for m in grid if m != 2.0},
           "full_minus_shrinkage": {f"{m:g}": cluster_boot(A[m] - S, cl) for m in grid},
           "seconds": round(time.time() - t0)}
    (OUT / "a1_gate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"alpha": cmd_alpha, "gate": cmd_gate}[sys.argv[1]]()
