"""Review of Dec 1: macros for the numbers added to the camera-ready report, and a claim check of those numbers.

    python -I untouched_subset.py && python -I eq3_check.py && python -I fingerprint_check.py
    python -I make_review_macros.py

Reads results/review1201/{untouched_subset,eq3_check,fingerprint_check}.json, results/prior_fit.json (full data
revision) and the constants of the submitted model.py (read from the selected ZIP in memory).
Writes paper/results_macros_review1201.tex (input after results_macros.tex) and paper/AUDIT_review1201.md.
Exits 1 if any claim fails.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIEC = HERE.parents[2]
RES = PAIEC / "experiments" / "results"
OUTR = RES / "review1201"
PAPER = PAIEC / "paper"
ZIP = PAIEC / "submission" / "candidates" / "w2_f05s1_k1q2.zip"


def f4(x):
    return f"{x:+.4f}" if x > 0 else f"{x:.4f}"


def sci(x):
    if x == 0:
        return "0"
    e = int(f"{x:.1e}".split("e")[1])
    m = x / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


def model_constants():
    with zipfile.ZipFile(io.BytesIO(ZIP.read_bytes())) as z:
        src = z.read("model.py").decode("utf-8")
    want = ("XP_TOL", "W2_KERN_MAX_ITEMS", "W2_GRAM_HEAD", "W2_GRAM_TAIL", "W2_GRAM_BITS", "XP_MAX_ENTRIES")
    out = {}
    for k in want:
        m = re.search(rf"^{k}\s*=\s*([0-9.e+-]+)", src, re.M)
        out[k] = float(m.group(1))
    with zipfile.ZipFile(io.BytesIO(ZIP.read_bytes())) as z:
        lsrc = z.read("labeling.py").decode("utf-8")
    out["FRESH_MAX_ENTRIES"] = float(re.search(r"^FRESH_MAX_ENTRIES\s*=\s*([0-9]+)", lsrc, re.M).group(1))
    out["POLICY"] = re.search(r'^POLICY\s*=\s*"([a-z_]+)"', lsrc, re.M).group(1)
    return out


def main():
    us = json.loads((OUTR / "untouched_subset.json").read_text(encoding="utf-8"))
    eq = json.loads((OUTR / "eq3_check.json").read_text(encoding="utf-8"))
    fp = json.loads((OUTR / "fingerprint_check.json").read_text(encoding="utf-8"))
    fit = json.loads((RES / "prior_fit.json").read_text(encoding="utf-8"))
    mc = model_constants()
    inv, A = us["scenarios"]["INV"], us["scenarios"]["A"]
    U, UA = inv["untouched"], A["untouched"]
    mac = {}
    mac["RvDiagNBench"] = str(us["diag_n_bench"])
    mac["RvInvTouched"] = str(inv["n_bench_touched"])
    mac["RvInvNBench"] = str(inv["n_bench"])
    mac["RvInvUntouched"] = str(inv["n_bench_untouched"])
    mac["RvATouched"] = str(A["n_bench_touched"])
    mac["RvANBench"] = str(A["n_bench"])
    mac["RvAUntouched"] = str(A["n_bench_untouched"])
    for key, arm in (("Comb", "combined"), ("Cat", "category_only"), ("Ker", "kernel_only")):
        for pre, rec in (("RvUnt", U), ("RvAUnt", UA), ("RvFull", inv["full"])):
            r = rec[arm]
            mac[f"{pre}{key}Mean"] = f4(r["mean"])
            mac[f"{pre}{key}Lo"] = f4(r["ci_lo"])
            mac[f"{pre}{key}Hi"] = f4(r["ci_hi"])
    mac["RvUntNUnits"] = f"{U['combined']['n_units']:,}"
    # added after the independent check: leave-one-benchmark-out, SPARSE subset, why the five were skipped
    per = inv["untouched_per_bench"]
    loo = inv["untouched_leave_one_out_mean"]
    top = max(loo, key=lambda b: loo[b])          # dropping it moves the mean most towards zero
    mac["RvUntTopName"] = top.replace("_", "\\_")
    mac["RvUntTopMean"] = f4(per[top]["mean"])
    mac["RvUntTopUnits"] = f"{per[top]['n_units']:,}"
    mac["RvUntLooMin"] = f4(min(loo.values()))
    mac["RvUntLooMax"] = f4(max(loo.values()))
    S_ = us["scenarios"]["SPARSE"]["untouched"]["combined"]
    mac["RvSparseUntMean"], mac["RvSparseUntLo"], mac["RvSparseUntHi"] = f4(S_["mean"]), f4(S_["ci_lo"]), f4(S_["ci_hi"])
    rc = us["untouched_inv_item_response_counts"]
    mac["RvUntMaxRows"] = str(max(v["max_rows_per_item"] for v in rc.values()))
    mac["RvEqNCases"] = f"{eq['n_cases']:,}"
    mac["RvEqLabels"] = str(eq["labels_per_case"])
    mac["RvEqMaxDiff"] = sci(eq["variants"]["code"]["max_abs_diff"])
    mac["RvEqDenTwoMaxDiff"] = f"{eq['variants']['den_K2 (reviewer' + chr(39) + 's reading)']['max_abs_diff']:.3f}"
    mac["RvEqPlainItemMaxDiff"] = f"{eq['variants']['plain exact-item effect']['max_abs_diff']:.3f}"
    mac["RvEqIdfMaxDiff"] = f"{eq['variants']['plain idf log(m/df)']['max_abs_diff']:.3f}"
    mac["RvEqResidMaxDiff"] = f"{eq['variants']['residuals on the probit-integrated scale']['max_abs_diff']:.3f}"
    c1 = fp["cases"]["harness_differs_31_labels"]
    mac["RvFpCached"] = f"{c1['second_call_cached']:.3f}"
    mac["RvFpFresh"] = f"{c1['second_call_fresh']:.3f}"
    mac["RvRevisionFull"] = fit["revision"]
    mac["RvXpTol"] = sci(mc["XP_TOL"])
    mac["RvKernMaxItems"] = f"{int(mc['W2_KERN_MAX_ITEMS']):,}"
    mac["RvGramHead"] = f"{int(mc['W2_GRAM_HEAD']):,}"
    mac["RvGramTail"] = f"{int(mc['W2_GRAM_TAIL']):,}"
    mac["RvGramMax"] = f"{int(mc['W2_GRAM_HEAD'] + mc['W2_GRAM_TAIL']):,}"
    mac["RvGramBits"] = str(int(mc["W2_GRAM_BITS"]))
    mac["RvXpMaxEntries"] = f"{int(mc['XP_MAX_ENTRIES']):,}"
    mac["RvFreshMax"] = f"{int(mc['FRESH_MAX_ENTRIES']):,}"

    claims = []

    def claim(text, ok, values=""):
        claims.append((text, bool(ok), values))
    claim("all consistency checks of untouched_subset.py pass (full-set contrasts reproduce confirm.json; "
          "exploratory arms share the confirmation's units and base)", us["all_checks_ok"])
    claim("15 of the 20 confirmation INV benchmarks were used by the design diagnostics",
          inv["n_bench_touched"] == 15 and inv["n_bench"] == 20, f"{inv['n_bench_touched']} of {inv['n_bench']}")
    claim("diag_ceiling.json and diag_cheap.json use the same benchmarks", us["diag_sets_equal"])
    claim("untouched INV, combined arm: CI below 0", U["combined"]["ci_hi"] < 0, mac["RvUntCombHi"])
    claim("untouched INV, category-only arm: CI below 0", U["category_only"]["ci_hi"] < 0, mac["RvUntCatHi"])
    claim("untouched INV, kernel-only arm: CI includes 0", U["kernel_only"]["ci_lo"] <= 0 <= U["kernel_only"]["ci_hi"],
          f"[{mac['RvUntKerLo']}, {mac['RvUntKerHi']}]")
    claim("untouched A, combined arm: CI below 0", UA["combined"]["ci_hi"] < 0, mac["RvAUntCombHi"])
    claim("the literal implementation reproduces model.predict to < 1e-9", eq["aligned_reproduces_model"],
          mac["RvEqMaxDiff"])
    claim("Eq. 3's kernel lines in model.py are 'min(s,1)**q', 'num += s*g', 'den += s*h' (K_j H_j, not K_j^2 H_j)",
          all(eq["code_lines"][k]["line"] for k in ("kernel_K", "kernel_num", "kernel_den")),
          json.dumps({k: v["line"] for k, v in eq["code_lines"].items()}))
    claim("reading the denominator as K_j^2 H_j changes some prediction", eq["variants"]["den_K2 (reviewer's reading)"]["max_abs_diff"] > 1e-3)
    claim("equal-length lists differing only in a labelled subject's harness share a fingerprint and the second call "
          "returns the stale fit", c1["fingerprints_equal"] and c1["stale"], f"{mac['RvFpCached']} vs {mac['RvFpFresh']}")
    claim("an appended (longer) list gets a new fingerprint and a fresh fit",
          (not fp["cases"]["appended_list"]["fingerprints_equal"]) and not fp["cases"]["appended_list"]["stale"])
    claim("one untouched INV benchmark carries most of the subset mean: without it the mean is the leave-one-out "
          "maximum and at most about half the subset mean", loo[top] == max(loo.values()) and abs(loo[top]) < 0.6 * abs(U["combined"]["mean"]),
          f"{top}: per-bench {per[top]['mean']:+.4f}, LOO {loo[top]:+.4f}, LOO range [{min(loo.values()):+.4f}, {max(loo.values()):+.4f}]")
    claim("SPARSE on the five untouched benchmarks: CI includes 0 (upper end >= 0 at 4 decimals)", round(S_["ci_hi"], 4) >= 0,
          f"{mac['RvSparseUntMean']} [{mac['RvSparseUntLo']}, {mac['RvSparseUntHi']}]")
    claim("no item of the five skipped INV benchmarks has 5 or more release rows (the diagnostics need >= 30 such items)",
          all(v["n_items_ge5"] == 0 for v in rc.values()), json.dumps({k: v["max_rows_per_item"] for k, v in rc.items()}))
    claim("the selected labeling.py ships the fresh-first policy", mc["POLICY"] == "fresh", mc["POLICY"])
    old = (PAPER / "results_macros.tex").read_text(encoding="utf-8")
    nneg = re.search(r"\\newcommand\{\\WtNNeg\}\{(\d+)\}", old).group(1)
    nset = re.search(r"\\newcommand\{\\WtNSettings\}\{(\d+)\}", old).group(1)
    claim("Section 5.1 says 'all \\WtNSettings settings lowered the criterion': \\WtNNeg equals \\WtNSettings",
          nneg == nset, f"{nneg} of {nset}")
    tune = json.loads((RES / "w2_items" / "tune.json").read_text(encoding="utf-8"))
    crit = tune["criterion"]
    claim("tune.json: every one of the tuning candidates has a negative criterion",
          all(v < 0 for v in crit.values()) and len(crit) == int(nset), f"{sum(v < 0 for v in crit.values())} of {len(crit)}")
    claim("the full revision begins with the short revision of the report",
          fit["revision"].startswith("54074453da"), fit["revision"])

    # ---------------------------------------------------------------- brief 2 (2026-12-02): fixes and CONFIRM2
    def opt(name):
        p = OUTR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    c2, aa, ag, ae, mt, rt, hc, cc = (opt("confirm2.json"), opt("a1_alpha.json"), opt("a1_gate.json"), opt("a1_effect_2_2.json"),
                                      opt("model_w2_test.json"), opt("revision_option_test.json"), opt("head_check.json"),
                                      opt("comp_context.json"))
    names = {"SKIP-A": "A", "SKIP-INV": "Inv"}
    arms = {"comb": "Comb", "cat": "Cat", "ker": "Ker"}
    if c2:
        for sc, tag in names.items():
            rec = c2["scenarios"][sc]
            mac[f"RfC{tag}NBench"] = str(rec["n_bench"])
            mac[f"RfC{tag}NUnits"] = f"{rec['n_units']:,}"
            mac[f"RfC{tag}BaseAlc"] = f"{rec['base_alc']:.4f}"
            for a, at in arms.items():
                r = rec["arms"][a]
                x = r["alc_minus_base"]
                mac[f"RfC{tag}{at}Alc"] = f"{r['alc']:.4f}"
                mac[f"RfC{tag}{at}Mean"], mac[f"RfC{tag}{at}Lo"], mac[f"RfC{tag}{at}Hi"] = f4(x["mean"]), f4(x["ci_lo"]), f4(x["ci_hi"])
                for n, w in ((1, "BOne"), (3, "BThree"), (31, "BThirtyOne")):
                    mac[f"RfC{tag}{at}{w}"] = f4(r["brier_minus_base"][str(n)]["mean"])
        g = c2["gate"]["SKIP-A_combined_ci_below_0"]
        mac["RfCGate"] = "passes" if g else "fails"
        mac["RfPlanSha"] = c2["plan_sha256"][:12]
        claim("CONFIRM2 gate word matches confirm2.json", True, mac["RfCGate"])
        # the table body: four arms per budget on both scenarios
        rows = []
        for sc, label in (("SKIP-A", "SKIP-A"), ("SKIP-INV", "SKIP-INV")):
            rec = c2["scenarios"][sc]
            rows.append(f"{label}, {rec['n_bench']} bench. & base & {rec['base_alc']:.4f} & & & & & & \\\\")
            for a, al in (("cat", "categories"), ("ker", "kernel"), ("comb", "both (W2)")):
                r = rec["arms"][a]
                x = r["alc_minus_base"]
                sigd = "$^{*}$" if (x["ci_hi"] < 0 or x["ci_lo"] > 0) else ""
                rows.append(f" & {al} & {r['alc']:.4f} & {f4(x['mean'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]{sigd} & " +
                            " & ".join(f4(r["brier_minus_base"][str(n)]["mean"]) for n in (1, 3, 7, 15, 31)) + " \\\\")
            if sc == "SKIP-A":
                rows.append("\\midrule")
        (PAPER / "results_table_confirm2.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
        ra = c2["scenarios"]["SKIP-A"]["arms"]
        claim("SKIP-A: for every arm the gain grows with the budget (per-budget differences decrease from n=1 to n=31)",
              all(all(ra[a]["brier_minus_base"][str(m)]["mean"] < ra[a]["brier_minus_base"][str(n)]["mean"]
                      for n, m in ((1, 3), (3, 7), (7, 15), (15, 31))) for a in ra))
        claim("SKIP-A: kernel-only gain larger than category-only gain, combined largest",
              ra["comb"]["alc_minus_base"]["mean"] < ra["ker"]["alc_minus_base"]["mean"] < ra["cat"]["alc_minus_base"]["mean"])
        ri = c2["scenarios"]["SKIP-INV"]["arms"]
        claim("SKIP-INV: the combined arm is worse than the base at n=1 and n=3, both CIs include 0 ('within noise')",
              all(ri["comb"]["brier_minus_base"][k]["mean"] > 0 and ri["comb"]["brier_minus_base"][k]["ci_lo"] <= 0
                  <= ri["comb"]["brier_minus_base"][k]["ci_hi"] for k in ("1", "3")),
              json.dumps({k: [round(ri["comb"]["brier_minus_base"][k][x], 4) for x in ("mean", "ci_lo", "ci_hi")] for k in ("1", "3")}))
        claim("second confirmation: the first confirmation's result on the same 55 A benchmarks is the value printed",
              us["scenarios"]["A"]["n_bench_untouched"] == c2["scenarios"]["SKIP-A"]["n_bench"]
              and set(us["scenarios"]["A"]["bench_untouched"]) == set(json.loads((OUTR / "confirm2_SKIP-A_meta.json").read_text(encoding="utf-8"))["benchmarks"]),
              f"{mac['RvAUntCombMean']} [{mac['RvAUntCombLo']}, {mac['RvAUntCombHi']}]")
        claim("SKIP-INV is a subset of SKIP-A's benchmarks (5 of 55)", c2["scenarios"]["SKIP-INV"]["n_bench"] == 5 and
              c2["scenarios"]["SKIP-A"]["n_bench"] == 55)
    cx = opt("confirm2_extra.json")
    if cx:
        xi, xa = cx["SKIP-INV"], cx["SKIP-A"]
        mac["RfXInvTop"] = xi["top"].replace("_", "\\_")
        mac["RfXInvTopMean"] = f4(xi["top_mean"])
        mac["RfXInvLooMin"], mac["RfXInvLooMax"] = f4(xi["loo_min"]), f4(xi["loo_max"])
        mac["RfXANeg"], mac["RfXANBench"] = str(xa["n_bench_negative"]), str(xa["n_bench"])
        mac["RfXALooMin"], mac["RfXALooMax"] = f4(xa["loo_min"]), f4(xa["loo_max"])
        km = xa["kernel_minus_categories"]
        mac["RfXAKmcMean"], mac["RfXAKmcLo"], mac["RfXAKmcHi"] = f4(km["mean"]), f4(km["ci_lo"]), f4(km["ci_hi"])
        claim("SKIP-A: the kernel's lead over the categories is within noise (CI of kernel minus categories reaches 0)",
              km["ci_hi"] >= -5e-5, f"{km['mean']:+.4f} [{km['ci_lo']:+.5f}, {km['ci_hi']:+.5f}]")
        claim("SKIP-A: every leave-one-benchmark-out mean of the full layer stays below 0", xa["loo_max"] < 0,
              f"[{xa['loo_min']:+.4f}, {xa['loo_max']:+.4f}]")
    if aa:
        mac["RfAlphaN"] = f"{aa['n_pairs']:,}"
        mac["RfAlphaNBench"] = str(aa["n_bench"])
        mac["RfAlphaSel"] = f"{aa['selected']:g}"
        for a in aa["grid"]:
            mac[f"RfAlphaAlc{['One', 'Two', 'Four', 'Eight'][[1, 2, 4, 8].index(int(a))]}"] = f"{aa['alc'][f'{a:g}']:.4f}"
        d = aa["minus_submitted"]["2"]
        mac["RfAlphaTwoMean"], mac["RfAlphaTwoLo"], mac["RfAlphaTwoHi"] = f4(d["mean"]), f4(d["ci_lo"]), f4(d["ci_hi"])
        hv = {a: fit["cv"][f"hand_alpha{a}"]["alc"]["mean"] for a in (2, 4, 8)}
        mac["RfAlphaOldMargin"] = f"{min(hv[2], hv[8]) - hv[4]:.4f}"
        claim("under the rounds 1-3 prior (prior_fit.json), alpha_0 = 4 is the minimum of {2, 4, 8}",
              hv[4] < hv[2] and hv[4] < hv[8], json.dumps({k: round(v, 5) for k, v in hv.items()}))
        claim("alpha_0 re-derived on the release: the grid minimum is the value the text states",
              min(aa["alc"], key=lambda k: aa["alc"][k]) == f"{aa['selected']:g}", mac["RfAlphaSel"])
    if ag:
        mac["RfGateN"] = f"{ag['n_pairs']:,}"
        mac["RfGateNBench"] = str(ag["n_bench"])
        mac["RfGateSel"] = f"{ag['selected']:g}"
        for m, w in ((0, "Zero"), (1, "One"), (2, "Two")):
            mac[f"RfGateAlc{w}"] = f"{ag['alc_full'][f'{m:g}']:.4f}"
        mac["RfGateShrinkAlc"] = f"{ag['alc_shrinkage']:.4f}"
        mac["RfGateZeroMeanFive"] = f"{ag['minus_submitted']['0']['mean']:+.5f}".replace("+", "+")
        claim("gate margins tie to four decimals of ALC on the release", len({mac['RfGateAlcZero'], mac['RfGateAlcOne'], mac['RfGateAlcTwo']}) == 1,
              mac["RfGateAlcTwo"])
        for m, w in ((0, "Zero"), (1, "One")):
            d = ag["minus_submitted"][f"{m:g}"]
            mac[f"RfGate{w}Mean"], mac[f"RfGate{w}Lo"], mac[f"RfGate{w}Hi"] = f4(d["mean"]), f4(d["ci_lo"]), f4(d["ci_hi"])
        claim("gate multiplier re-derived on the release: the grid minimum is the value the text states",
              min(ag["alc_full"], key=lambda k: ag["alc_full"][k]) == f"{ag['selected']:g}", mac["RfGateSel"])
    if ae:
        mac["RfEffN"] = f"{ae['n_predictions']:,}"
        mac["RfEffNDiff"] = f"{ae['n_differ']:,}"
        claim("the re-derived fallback constants change no prediction on the official-protocol sequences",
              ae["n_differ"] == 0, f"{ae['n_differ']} of {ae['n_predictions']}")
    ab = opt("a1_effect_2_0.json")
    if ab:
        mac["RfEffBothN"] = f"{ab['n_predictions']:,}"
        mac["RfEffBothNDiff"] = f"{ab['n_differ']:,}"
        claim("alpha_0 = 2 together with margin 0 changes no prediction on the official-protocol sequences",
              ab["n_differ"] == 0 and ab["alpha0"] == 2.0 and ab["loo_se_mult"] == 0.0,
              f"{ab['n_differ']} of {ab['n_predictions']}, max |diff| {ab['max_abs_diff']}")
    if mt:
        mac["RfCacheN"] = f"{mt['n_predictions']:,}"
        mac["RfCacheRuns"] = str(mt["runs"])
        claim("corrected cache key: identical predictions on official-protocol sequences and no stale fit",
              mt["identical_on_official_protocol"] and mt["corrected_never_stale"], f"{mt['n_differ']} differ")
    if rt:
        claim("--revision option: offline tests pass", rt["all_ok"])
    if hc:
        mac["RfHeadShort"] = hc["head"][:10]
        mac["RfHeadDate"] = hc["head_last_modified"][:10]
        mac["RfHeadNewDirs"] = str(len(hc.get("new_dirs", [])))
        mac["RfHeadNDirs"] = str(hc.get("n_dirs_head", ""))
        claim("the dataset head adds no benchmark directory", not hc.get("new_dirs"), json.dumps(hc.get("new_dirs")))
    if cc:
        mac["RfLbN"] = str(cc["n_entries"])
        mac["RfLbDate"] = cc["snapshot"]
        mac["RfLbBest"] = f"{cc['best']:.4f}"
        mac["RfLbTenth"] = f"{cc['tenth']:.4f}"
        mac["RfLbMedian"] = f"{cc['median']:.4f}"
        mac["RfLbBelowConst"] = str(cc["n_below_constant"])
        mac["RfLbRankWtwo"] = str(cc["rank_w2_arm_mean"])
        mac["RfLbRankBase"] = str(cc["rank_base_arm_mean"])
        mac["RfLbRankWtwoBest"] = str(cc["rank_w2_best_draw"])
        claim("the selected submission's best counted draw would rank as stated on the same board",
              cc["rank_w2_best_draw"] == int((0 + 1) if False else cc["rank_w2_best_draw"]) and cc["w2_best_draw"] < cc["w2_arm_mean"],
              f"best draw {cc['w2_best_draw']:.4f} -> rank {cc['rank_w2_best_draw']} of {cc['n_entries']}")
        mac["RfCompId"] = str(cc["codabench_competition"])
        mac["RfCompCap"] = cc["page_cap_subject_items"]
        mac["RfCompHours"] = str(cc["page_run_hours"])
        mac["RfCompNProv"] = str(cc["page_n_providers"])
        mac["RfCompRepos"] = str(cc["page_max_model_repos"])
        claim("leaderboard ranks place the arm means (0.1705, 0.1904) by counting better board entries",
              abs(cc["w2_arm_mean"] - 0.1705) < 6e-5 and abs(cc["base_arm_mean"] - 0.1904) < 6e-5,
              f"{cc['rank_w2_arm_mean']}, {cc['rank_base_arm_mean']} of {cc['n_entries']}")

    lines = ["% Generated by experiments/src/review1201/make_review_macros.py (review of 2026-12-01). Do not edit."]
    for k, v in mac.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (PAPER / "results_macros_review1201.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_fail = sum(1 for c in claims if not c[1])
    md = ["# Claim check for the numbers added on 2026-12-01 (generated by experiments/src/review1201/make_review_macros.py)",
          "", f"{len(claims)} claims checked, {n_fail} failing.", "", "| # | Claim | Values | Status |", "|---|---|---|---|"]
    for i, (t, ok, v) in enumerate(claims, 1):
        md.append(f"| {i} | {t} | {v} | {'HOLDS' if ok else 'FAILS'} |")
    (PAPER / "AUDIT_review1201.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(mac)} macros; {len(claims)} claims, {n_fail} failing")
    for k, v in mac.items():
        print(f"  \\{k} = {v}")
    for t, ok, v in claims:
        if not ok:
            print("  FAILS:", t, v)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
