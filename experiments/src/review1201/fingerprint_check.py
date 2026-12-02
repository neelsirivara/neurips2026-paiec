"""Review of Dec 1 (P2): the fit cache key of the submitted model.py.

    python -I fingerprint_check.py

_xp_fingerprint (model.py lines 1028-1044) hashes the list length and, for up to ~72 sampled entries, the label,
normalized_name, benchmark_id and the first 96 characters of item_content.  Both caches (_xp_state, _w2_state) use
it.  This script builds two lists of equal length that differ only in the harness of one labelled subject (and,
separately, only in an entry that the fingerprint does not sample), calls predict on the second list right after the
first without clearing the cache, and compares with a fresh call.  The submitted model.py is read from the ZIP in
memory; nothing under submission/ is written.  Writes results/review1201/fingerprint_check.json.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eq3_check import M, ZIP_SHA, OUT  # noqa: E402


def subj(name, harness="default"):
    return {"normalized_name": name, "provider": "p", "release_date": "2025-06", "access_date": "", "harness": harness,
            "harness_version": "", "reasoning_effort": "", "subject_features_extra": ""}


def item(k):
    return {"benchmark_id": "B1", "item_content": f"Question {k}: compute {k} plus {k * 7 % 13}.",
            "item_features": "topic=%s" % ("alg" if k % 2 else "geo"), "interactors": ""}


def base_list(n):
    out = []
    for k in range(n):
        s = subj("model-a") if k % 3 else subj("model-b")
        out.append([[s, item(k % 11)], 1 if (k * 5) % 7 < 4 else 0])
    return out


def run_pair(l1, l2, target):
    M.xp_clear_cache()
    M.predict(copy.deepcopy(target), l1)
    stale = M.predict(copy.deepcopy(target), l2)
    M.xp_clear_cache()
    fresh = M.predict(copy.deepcopy(target), l2)
    return {"fingerprints_equal": M._xp_fingerprint(l1) == M._xp_fingerprint(l2), "second_call_cached": stale,
            "second_call_fresh": fresh, "stale": abs(stale - fresh) > 1e-12}


def main():
    res = {"zip_sha256": ZIP_SHA, "cases": {}}
    # case 1: 31 labels; model-b's harness differs in the second list (the reviewer's case)
    l1 = base_list(31)
    l2 = copy.deepcopy(l1)
    for e in l2:
        if e[0][0]["normalized_name"] == "model-b":
            e[0][0]["harness"] = "agent"
    target = [subj("model-b", "agent"), item(3)]
    res["cases"]["harness_differs_31_labels"] = run_pair(l1, l2, target)
    # case 2: 200 labels; one unsampled entry's label differs (fingerprint samples every n//64-th entry + last 8)
    l1 = base_list(200)
    l2 = copy.deepcopy(l1)
    step = max(1, 200 // 64)
    sampled = set(range(0, 200, step)) | set(range(192, 200))
    k = next(i for i in range(200) if i not in sampled)
    l2[k][1] = 1 - l2[k][1]
    res["cases"]["unsampled_label_differs_200_labels"] = dict(run_pair(l1, l2, [subj("model-a"), item(k % 11)]),
                                                             changed_index=k)
    # case 3: the official pattern: the next checkpoint appends labels, so the length grows
    l1 = base_list(31)
    l2 = l1 + base_list(62)[31:]
    res["cases"]["appended_list"] = run_pair(l1, l2, [subj("model-a"), item(3)])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fingerprint_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k_, v in res["cases"].items():
        print(k_, json.dumps(v))


if __name__ == "__main__":
    main()
