"""B2: the competition's public leaderboard as saved on disk (Codabench phase 29785; snapshot of 2026-10-29).

    python -I comp_context.py  ->  experiments/results/review1201/comp_context.json

Reads neurips_challenges/leaderboards/cb_paiec_1029_p{1,2,3}.json (public board: each user's best draw, Brier ALC).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LB = HERE.parents[3] / "leaderboards"
OUT = HERE.parents[1] / "results" / "review1201"
SUB_ID = 1019682
ARM_W2, ARM_BASE = 0.1705, 0.1904   # \ArWtwoMean, \ArBaseMean (draws.json), only to place them on the board


def main():
    subs = []
    for k in (1, 2, 3):
        p = LB / f"cb_paiec_1029_p{k}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        subs += d.get("submissions", [])
    rows = []
    for s in subs:
        sc = next((float(x["score"]) for x in s["scores"] if x.get("column_key") == "brier"), None)
        if sc is not None:
            rows.append((sc, s["owner"], int(s["id"]), s.get("created_when", "")))
    rows.sort()
    scores = np.array([r[0] for r in rows])
    ours = [i for i, r in enumerate(rows) if r[2] == SUB_ID]
    dr = json.loads((HERE.parents[1] / "results" / "w2_items" / "draws.json").read_text(encoding="utf-8"))
    w2 = dr["arms"]["w2_f05s1_k1q2"]["alc"]
    base = dr["arms"]["xp_level_m050"]["alc"]
    w2m = w2["mean"] if isinstance(w2, dict) else float(np.mean(w2))
    bm = base["mean"] if isinstance(base, dict) else float(np.mean(base))
    res = {"snapshot": "2026-10-29", "n_entries": len(rows), "n_users": len({r[1] for r in rows}),
           "best": float(scores[0]), "tenth": float(scores[9]), "median": float(np.median(scores)),
           "worst": float(scores[-1]), "n_below_constant": int((scores < 0.25).sum()),
           "submission_on_board": bool(ours), "rank_of_submission_draw": (ours[0] + 1) if ours else None,
           "w2_arm_mean": w2m, "base_arm_mean": bm,
           "rank_w2_arm_mean": int((scores < w2m).sum()) + 1, "rank_base_arm_mean": int((scores < bm).sum()) + 1}
    # like for like: the best counted draw of each arm against other users' best draws
    def draws_of(arm):
        ids = dr["arms"][arm]["draws"]
        return [float(dr["draws"][str(i)]["alc"]) for i in ids]
    w2_best, base_best = min(draws_of("w2_f05s1_k1q2")), min(draws_of("xp_level_m050"))
    res.update({"w2_best_draw": w2_best, "base_best_draw": base_best,
                "rank_w2_best_draw": int((scores < w2_best).sum()) + 1,
                "rank_base_best_draw": int((scores < base_best).sum()) + 1})
    # facts from the saved competition page (2026-10-26)
    import re
    page = (HERE.parents[3] / "_downloads" / "paiec_deepdive_2026-10-26" / "pages" / "competition.txt").read_text(encoding="utf-8")
    res["page_cap_subject_items"] = re.search(r"capped at ([\d,]+) unique subject", page).group(1)
    res["page_run_hours"] = int(re.search(r"Each run has (\d+) hours", page).group(1))
    provs = re.search(r"inference APIs from ([^.]*)\.", page).group(1)
    res["page_n_providers"] = len([p for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", provs) if p.strip()])
    res["page_max_model_repos"] = int(re.search(r"Up to (\d+) model repositories", page).group(1))
    res["codabench_competition"] = int(json.loads((LB / "cb_17828.json").read_text(encoding="utf-8"))["id"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comp_context.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
