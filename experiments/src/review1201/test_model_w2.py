"""A2 test: experiments/src/model_w2.py (complete cache key) against the submitted archive's model.py.

    python -I test_model_w2.py   ->  experiments/results/review1201/model_w2_test.json

(1) Official-protocol sequences: synthetic runs (6-12 pairs on 2-3 benchmarks, items with text and features), one
    global list per checkpoint that extends the previous one (budgets 1, 3, 7, 15, 31), every evaluation item predicted
    at every checkpoint, in one process without clearing caches (as a scoring worker would): predictions must be
    bit-identical between the two models.  Each checkpoint is run twice, with the same list object and with a fresh
    copy per call.
(2) The two stale-fit cases of fingerprint_check.py: the corrected model must refit (equal to a fresh fit).
"""
import copy
import io
import json
import random
import sys
import types
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PAIEC = HERE.parents[2]
ZIP = PAIEC / "submission" / "candidates" / "w2_f05s1_k1q2.zip"
OUT = PAIEC / "experiments" / "results" / "review1201"


def load(name, src):
    mod = types.ModuleType(name)
    mod.__file__ = name
    sys.modules[name] = mod
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


with zipfile.ZipFile(io.BytesIO(ZIP.read_bytes())) as z:
    OLD = load("submitted_model", z.read("model.py").decode("utf-8"))
NEW = load("model_w2", (PAIEC / "experiments" / "src" / "model_w2.py").read_text(encoding="utf-8"))

WORDS = ["apple", "river", "matrix", "prime", "vector", "orbit", "solve", "graph", "token", "energy", "tensor", "limit"]


def make_run(rng):
    benches = [f"B{k}" for k in range(rng.randint(2, 3))]
    subs = [{"normalized_name": f"m{k}", "provider": "p", "release_date": f"2025-0{1 + k % 9}", "access_date": "",
             "harness": rng.choice(["default", "agent"]), "harness_version": "", "reasoning_effort": rng.choice(["", "high"]),
             "subject_features_extra": ""} for k in range(rng.randint(4, 7))]
    items = {b: [{"benchmark_id": b, "item_content": " ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 30))) + f" {k}",
                  "item_features": f"topic={rng.choice(['a', 'b', 'c'])};fmt={rng.choice(['mc', 'open'])}",
                  "interactors": ""} for k in range(90)] for b in benches}
    pairs = []
    for _ in range(rng.randint(6, 12)):
        s, b = rng.choice(subs), rng.choice(benches)
        pool = list(range(90))
        rng.shuffle(pool)
        pairs.append((s, b, pool[:45], pool[45:]))
    ability = {id(s): rng.gauss(0, 1) for s in subs}
    diff = {(b, k): rng.gauss(0, 1) for b in benches for k in range(90)}

    def lab(s, b, k):
        return 1 if rng.random() < 1 / (1 + 2.718 ** (diff[(b, k)] - ability[id(s)])) else 0
    labels = {(id(s), b, k): lab(s, b, k) for s, b, acq, ev in pairs for k in acq}
    seq, lst = [], []
    for n in (1, 3, 7, 15, 31):
        for s, b, acq, ev in pairs:
            have = sum(1 for e in lst if e[0][0] is s and e[0][1]["benchmark_id"] == b)
            for k in acq[have:n]:
                lst.append([[s, items[b][k]], labels[(id(s), b, k)]])
        seq.append((n, list(lst)))
    targets = [[s, items[b][k]] for s, b, acq, ev in pairs for k in ev[:15]]
    return seq, targets


def main():
    rng = random.Random(20261202)
    n_pred, n_diff, max_abs = 0, 0, 0.0
    OLD.xp_clear_cache()
    NEW.xp_clear_cache()
    runs = 30
    for r in range(runs):
        seq, targets = make_run(rng)
        for n, lst in seq:
            for mode in ("same_object", "copy_per_call"):
                for t in targets:
                    l_old = lst if mode == "same_object" else copy.deepcopy(lst)
                    l_new = lst if mode == "same_object" else copy.deepcopy(lst)
                    a, b = OLD.predict(copy.deepcopy(t), l_old), NEW.predict(copy.deepcopy(t), l_new)
                    n_pred += 1
                    if a != b:
                        n_diff += 1
                        max_abs = max(max_abs, abs(a - b))
    # stale-fit cases (as fingerprint_check.py)
    sys.path.insert(0, str(HERE))
    import fingerprint_check as fc  # noqa: E402
    stale = {}
    l1 = fc.base_list(31)
    l2 = copy.deepcopy(l1)
    for e in l2:
        if e[0][0]["normalized_name"] == "model-b":
            e[0][0]["harness"] = "agent"
    cases = {"harness_differs_31_labels": (l1, l2, [fc.subj("model-b", "agent"), fc.item(3)])}
    m1 = fc.base_list(200)
    m2 = copy.deepcopy(m1)
    m2[1][1] = 1 - m2[1][1]
    cases["unsampled_label_differs_200_labels"] = (m1, m2, [fc.subj("model-a"), fc.item(1)])
    for name, (x1, x2, tgt) in cases.items():
        rec = {}
        for tag, M in (("submitted", OLD), ("corrected", NEW)):
            M.xp_clear_cache()
            M.predict(copy.deepcopy(tgt), x1)
            second = M.predict(copy.deepcopy(tgt), x2)
            M.xp_clear_cache()
            fresh = M.predict(copy.deepcopy(tgt), x2)
            rec[tag] = {"second_call": second, "fresh": fresh, "stale": abs(second - fresh) > 1e-12}
        stale[name] = rec
    res = {"runs": runs, "n_predictions": n_pred, "n_differ": n_diff, "max_abs_diff": max_abs,
           "identical_on_official_protocol": n_diff == 0, "stale_cases": stale,
           "corrected_never_stale": all(not v["corrected"]["stale"] for v in stale.values()),
           "submitted_stale_in_both": all(v["submitted"]["stale"] for v in stale.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_w2_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if res["identical_on_official_protocol"] and res["corrected_never_stale"] else 1


if __name__ == "__main__":
    sys.exit(main())
