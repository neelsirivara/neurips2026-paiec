"""A1: how much the re-derived fallback constants change the submitted predictor's output.

    python -I a1_effect.py ALPHA MULT  ->  experiments/results/review1201/a1_effect.json

Runs model_w2 (the submitted model with the complete cache key, which test_model_w2.py shows to be prediction-identical
to the archive) with ALPHA0 = 4, LOO_SE_MULT = 2 (archive) and with the given values, on the official-protocol
sequences of test_model_w2.py (30 synthetic runs, growing global lists, budgets 0-31), and counts differing
predictions.  Budget 0 (empty list) is included.
"""
import copy
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_model_w2 as T  # noqa: E402

OUT = HERE.parents[1] / "results" / "review1201"


def main():
    alpha, mult = float(sys.argv[1]), float(sys.argv[2])
    M = T.NEW
    rng = random.Random(20261202)
    n, n_diff, mx = 0, 0, 0.0
    for r in range(30):
        seq, targets = T.make_run(rng)
        seq = [(0, [])] + seq
        for b, lst in seq:
            for t in targets:
                M.ALPHA0, M.LOO_SE_MULT = 4.0, 2.0
                M._SET_CACHE.clear()
                a = M.predict(copy.deepcopy(t), lst)
                M.ALPHA0, M.LOO_SE_MULT = alpha, mult
                M._SET_CACHE.clear()
                c = M.predict(copy.deepcopy(t), lst)
                n += 1
                if a != c:
                    n_diff += 1
                    mx = max(mx, abs(a - c))
    M.ALPHA0, M.LOO_SE_MULT = 4.0, 2.0
    res = {"alpha0": alpha, "loo_se_mult": mult, "n_predictions": n, "n_differ": n_diff, "max_abs_diff": mx}
    (OUT / "a1_effect.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / f"a1_effect_{alpha:g}_{mult:g}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
