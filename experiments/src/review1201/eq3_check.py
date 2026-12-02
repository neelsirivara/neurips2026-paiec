"""Review of Dec 1 (P1): Section 3's equations implemented literally, against the submitted model.py.

    python -I eq3_check.py

The submitted model.py is read from the selected ZIP (submission/candidates/w2_f05s1_k1q2.zip) in memory and
executed as a module; nothing under submission/ is written.  The "reader" predictor below is written from the
text of Section 3 only (Eqs. 2-3 and the paragraphs around them); the budget-0 prior o(s, i) is taken from the
module because Section 3 defers it to an appendix.  Each place where a literal reading could differ from the code
is a switch.  With every switch at the code's behaviour the reader must reproduce model.predict to rounding; each
switch is then flipped alone, to show what it changes.

Synthetic cases: one benchmark (plus a second one for cross-pair evidence), 31 labels in the global list, 4-5
subjects, items from 3 templates with an item_features category; some targets are new items, some were labelled
for another subject (the exact-item path).  Seeded; 400 cases.
Writes results/review1201/eq3_check.json.
"""
import io
import json
import math
import random
import sys
import types
import zipfile
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIEC = HERE.parents[2]
ZIP = PAIEC / "submission" / "candidates" / "w2_f05s1_k1q2.zip"
OUT = PAIEC / "experiments" / "results" / "review1201"


def load_model():
    raw = ZIP.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        src = z.read("model.py")
    mod = types.ModuleType("submitted_model")
    mod.__file__ = "<zip>/model.py"
    sys.modules["submitted_model"] = mod
    exec(compile(src, "<zip>/model.py", "exec"), mod.__dict__)
    return mod, hashlib.sha256(raw).hexdigest(), hashlib.sha256(src).hexdigest(), src.decode("utf-8")


M, ZIP_SHA, MODEL_SHA, MODEL_SRC = load_model()


def sig(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def logit(p):
    return math.log(p / (1.0 - p))


# ----------------------------------------------------------------------------- reader implementation
CODE = {  # every switch at the code's behaviour
    "den_power": 1,              # Eq. 3 denominator: sum K_j^den_power H_j   (reviewer's reading: 2)
    "cos_cap_and_skip": True,    # cos capped at 1, items with cos <= 0 skipped
    "tf": "sublinear",           # term frequency 1 + log(count)   (plain reading: "raw")
    "idf": "smooth",             # log((m + 1) / (df + 1)) + 1      (plain reading: "plain" = log(m / df))
    "text_norm": True,           # lower-case, collapse whitespace, head 1500 + tail 500 characters
    "resid_scale": "conditional",  # G_j, H_j from sigma(eta_e), the fitted conditional logit of entry e
                                   # (alternative: "marginal", the probit-integrated prediction of entry e)
    "exact_item": "code",        # exact-item effect as coded (Newton on c*eta + d; output (c*m + d)/sqrt(1 + pi/(8h)))
                                 # alternative "plain": d fitted on eta + d, added to the latent logit before probit
    "clip_before_kernel": True,  # p clipped to [0.01, 0.99] before sigma(logit p + eta_t), and clipped again after
    "sweeps": 25,                # at most 25 backfitting sweeps, tolerance 1e-4
}


def grams(text, sw):
    t = text
    if sw["text_norm"]:
        t = " ".join(str(text).lower().split())
        if len(t) > 2000:
            t = t[:1500] + " | " + t[-500:]
    mask = (1 << 18) - 1
    c = {}
    for i in range(max(len(t) - 3, 0)):
        h = __import__("zlib").crc32(t[i:i + 4].encode("utf-8")) & mask
        c[h] = c.get(h, 0) + 1
    if sw["tf"] == "sublinear":
        return {h: 1.0 + math.log(v) for h, v in c.items()}
    return {h: float(v) for h, v in c.items()}


def tfidf(g, df, m, sw):
    v = {}
    for h, x in g.items():
        if sw["idf"] == "smooth":
            w = x * (math.log((m + 1.0) / (df.get(h, 0) + 1.0)) + 1.0)
        else:
            d = df.get(h, 0)
            w = x * (math.log(m / d) if d > 0 else math.log(m + 1.0))
        v[h] = w
    n = math.sqrt(sum(w * w for w in v.values()))
    return {h: w / n for h, w in v.items()} if n > 0 else v


def reader_predict(target, labeled, sw):
    """Section 3 as written: Eq. 2 random effects + category effects, probit prediction, exact item, Eq. 3."""
    subj_t, item_t = target
    taus = [("mu", 2.0), ("bench", 1.5), ("subj", 0.5), ("pair", 0.6)]   # tau_mu=2 (selected), others Eq. 2
    rows = []
    for (s, i), y in labeled:
        o = min(max(M._subject_logit(s) + M._item_logit(i), -1.5), 1.5)
        rows.append({"s": M.xp_subject_key(s), "b": i["benchmark_id"], "item": (i["benchmark_id"], i["item_content"],
                     i["item_features"], i.get("interactors", "")), "y": float(y), "o": o, "feats": i["item_features"]})
    n = len(rows)

    def gkey(name, r):
        return {"mu": 0, "bench": r["b"], "subj": r["s"], "pair": (r["s"], r["b"])}[name]
    effects = []
    for name, tau in taus:
        idx = {}
        g = [idx.setdefault(gkey(name, r), len(idx)) for r in rows]
        effects.append({"name": name, "prec": 1 / tau ** 2, "tau": tau, "idx": idx, "g": g, "mem": list(range(n)),
                        "th": [0.0] * len(idx), "H": [0.0] * len(idx)})
    # category effects: key active for b if >= 2 values among b's distinct labelled items (share cap 1: no bind)
    distinct = {}
    for r in rows:
        distinct.setdefault(r["b"], {})
        distinct[r["b"]].setdefault(r["item"], dict(M._w2_parse_features(r["feats"])))
    active = {}
    for b, its in distinct.items():
        vals = {}
        for f in its.values():
            for k, v in f.items():
                vals.setdefault(k, set()).add(v)
        active[b] = sorted(k for k, vs in vals.items() if len(vs) >= 2)
    nr = max((len(a) for a in active.values()), default=0)
    for rk in range(nr):
        idx, g, mem = {}, [-1] * n, []
        for e, r in enumerate(rows):
            a = active.get(r["b"], [])
            if len(a) <= rk:
                continue
            v = distinct[r["b"]][r["item"]].get(a[rk])
            if v is None:
                continue
            g[e] = idx.setdefault((r["b"], a[rk], v), len(idx))
            mem.append(e)
        if mem:
            effects.append({"name": "cat%d" % rk, "prec": 1 / 0.5 ** 2, "tau": 0.5, "idx": idx, "g": g, "mem": mem,
                            "th": [0.0] * len(idx), "H": [0.0] * len(idx), "rank": rk})
    eta = [r["o"] for r in rows]
    for _ in range(sw["sweeps"]):
        mx = 0.0
        for t in effects:
            k = len(t["th"])
            G, H = [0.0] * k, [0.0] * k
            for e in t["mem"]:
                p = sig(eta[e])
                G[t["g"][e]] += rows[e]["y"] - p
                H[t["g"][e]] += p * (1 - p)
            step = [(G[j] - t["th"][j] * t["prec"]) / (H[j] + t["prec"]) for j in range(k)]
            for j in range(k):
                t["th"][j] += step[j]
            mx = max([mx] + [abs(x) for x in step])
            t["H"] = H
            for e in t["mem"]:
                eta[e] += step[t["g"][e]]
        if mx < 1e-4:
            break

    def latent(s, i):
        r = {"s": M.xp_subject_key(s), "b": i["benchmark_id"]}
        m = min(max(M._subject_logit(s) + M._item_logit(i), -1.5), 1.5)
        V = 0.0
        for t in effects:
            if t["name"].startswith("cat"):
                a = active.get(r["b"], [])
                f = dict(M._w2_parse_features(i["item_features"]))
                if t["rank"] < len(a) and f.get(a[t["rank"]]) is not None:
                    j = t["idx"].get((r["b"], a[t["rank"]], f.get(a[t["rank"]])))
                    if j is not None:
                        m += t["th"][j]
                        V += 1 / (t["H"][j] + t["prec"])
                continue
            j = t["idx"].get(gkey(t["name"], r))
            if j is None:
                V += t["tau"] ** 2
            else:
                m += t["th"][j]
                V += 1 / (t["H"][j] + t["prec"])
        return m, V

    m, V = latent(subj_t, item_t)
    ik_t = (item_t["benchmark_id"], item_t["item_content"], item_t["item_features"], item_t.get("interactors", ""))
    hits = [e for e, r in enumerate(rows) if r["item"] == ik_t]
    tau_d = 2.25
    if hits and sw["exact_item"] == "code":
        mp = m / math.sqrt(1 + math.pi * V / 8)
        c = math.sqrt(1 + math.pi / 8 * tau_d ** 2)
        d, h = 0.0, 1 / tau_d ** 2
        for _ in range(4):
            gg, h = -d / tau_d ** 2, 1 / tau_d ** 2
            for e in hits:
                p = sig(c * eta[e] + d)
                gg += rows[e]["y"] - p
                h += p * (1 - p)
            d += gg / h
        p = sig((c * mp + d) / math.sqrt(1 + math.pi / (8 * h)))
    elif hits:
        d, h = 0.0, 1 / tau_d ** 2
        for _ in range(4):
            gg, h = -d / tau_d ** 2, 1 / tau_d ** 2
            for e in hits:
                p = sig(eta[e] + d)
                gg += rows[e]["y"] - p
                h += p * (1 - p)
            d += gg / h
        p = sig((m + d) / math.sqrt(1 + math.pi * (V + 1 / h) / 8))
    else:
        p = sig(m / math.sqrt(1 + math.pi * V / 8))
    if sw["clip_before_kernel"]:
        p = min(max(p, 0.01), 0.99)
    # Eq. 3
    if sw["resid_scale"] == "conditional":
        pe = [sig(x) for x in eta]
    else:
        pe = []
        for (s, i), _ in labeled:
            mm, VV = latent(s, i)
            pe.append(sig(mm / math.sqrt(1 + math.pi * VV / 8)))
    G, H, order = {}, {}, []
    for e, r in enumerate(rows):
        if r["b"] != item_t["benchmark_id"]:
            continue
        if r["item"] not in G:
            order.append(r["item"])
        G[r["item"]] = G.get(r["item"], 0.0) + r["y"] - pe[e]
        H[r["item"]] = H.get(r["item"], 0.0) + pe[e] * (1 - pe[e])
    gl = [grams(ik[1], sw) for ik in order]
    df = {}
    for g in gl:
        for h_ in g:
            df[h_] = df.get(h_, 0) + 1
    mm_ = len(order)
    vt = tfidf(grams(item_t["item_content"], sw), df, mm_, sw)
    num = den = 0.0
    for ik, g in zip(order, gl):
        if ik == ik_t:
            continue
        vj = tfidf(g, df, mm_, sw)
        cs = sum(vt[h_] * vj[h_] for h_ in vt.keys() & vj.keys())
        if sw["cos_cap_and_skip"]:
            if cs <= 0:
                continue
            cs = min(cs, 1.0)
        K = cs ** 2
        num += K * G[ik]
        den += (K ** sw["den_power"]) * H[ik]
    eta_t = num / (den + 1.0) if order else 0.0
    out = sig(logit(p) + eta_t)
    if sw["clip_before_kernel"]:
        out = min(max(out, 0.01), 0.99)
    return out


# ----------------------------------------------------------------------------- synthetic cases
WORDS = ["apple", "river", "matrix", "prime", "vector", "orbit", "solve", "graph", "token", "energy", "tensor", "limit"]
TEMPLATES = ["Compute the {a} of the {b} when the {c} equals {n}.", "Which {a} best describes a {b} near the {c}? ({n})",
             "Prove that every {a} {b} has a {c} of order {n}."]


def make_case(rng):
    def subject(k):
        return {"normalized_name": f"model-{k}", "provider": rng.choice(["a", "b"]), "release_date": "2025-0%d" % (k + 1),
                "access_date": "", "harness": rng.choice(["default", "agent"]), "harness_version": "",
                "reasoning_effort": rng.choice(["", "high"]), "subject_features_extra": ""}
    subs = [subject(k) for k in range(rng.randint(4, 5))]
    ability = [rng.gauss(0, 1) for _ in subs]

    def item(bench, k):
        t = TEMPLATES[k % 3]
        txt = t.format(a=rng.choice(WORDS), b=rng.choice(WORDS), c=rng.choice(WORDS), n=rng.randint(1, 99))
        return {"benchmark_id": bench, "item_content": txt * rng.randint(1, 3),
                "item_features": "topic=%s;format=%s" % (["alg", "geo", "num"][k % 3], rng.choice(["mc", "open"])),
                "interactors": ""}
    items_b = [item("B1", k) for k in range(14)]
    items_c = [item("B2", k) for k in range(6)]
    diff = {id(i): (k % 3 - 1) * 1.2 + rng.gauss(0, 0.5) for k, i in enumerate(items_b + items_c)}
    labeled = []
    pool = [(s, i) for si, s in enumerate(subs) for i in items_b] + [(s, i) for s in subs[:2] for i in items_c]
    rng.shuffle(pool)
    for s, i in pool[:31]:
        a = ability[subs.index(s)]
        y = 1 if rng.random() < sig(a - diff[id(i)]) else 0
        labeled.append([[s, i], y])
    labelled_items = [e[0][1] for e in labeled if e[0][1]["benchmark_id"] == "B1"]
    if rng.random() < 0.5:                     # a new item of B1
        tgt_item = item("B1", rng.randint(0, 2))
    else:                                      # an item already labelled for another subject (exact-item path)
        tgt_item = rng.choice(labelled_items)
    tgt_subj = rng.choice(subs)
    return [tgt_subj, tgt_item], labeled


def main():
    rng = random.Random(20261201)
    cases = [make_case(rng) for _ in range(400)]
    variants = {"code": {}, "den_K2 (reviewer's reading)": {"den_power": 2},
                "no cos cap/skip": {"cos_cap_and_skip": False}, "raw tf": {"tf": "raw"},
                "plain idf log(m/df)": {"idf": "plain"}, "no text normalisation": {"text_norm": False},
                "residuals on the probit-integrated scale": {"resid_scale": "marginal"},
                "plain exact-item effect": {"exact_item": "plain"}, "no clipping": {"clip_before_kernel": False},
                "backfitting to 500 sweeps": {"sweeps": 500}}
    res = {"zip": str(ZIP.relative_to(PAIEC)).replace("\\", "/"), "zip_sha256": ZIP_SHA, "model_py_sha256": MODEL_SHA,
           "n_cases": len(cases), "labels_per_case": 31, "variants": {}}
    model_p = []
    for tgt, lab in cases:
        M.xp_clear_cache()
        model_p.append(M.predict(tgt, lab))
    n_exact = sum(1 for tgt, lab in cases if any(e[0][1] is tgt[1] for e in lab))
    res["n_cases_exact_item"] = n_exact
    for name, ch in variants.items():
        sw = dict(CODE, **ch)
        diffs, exact_diffs, new_diffs = [], [], []
        for (tgt, lab), pm in zip(cases, model_p):
            d = reader_predict(tgt, lab, sw) - pm
            diffs.append(abs(d))
            (exact_diffs if any(e[0][1] is tgt[1] for e in lab) else new_diffs).append(abs(d))
        res["variants"][name] = {"switch": ch, "max_abs_diff": max(diffs), "mean_abs_diff": sum(diffs) / len(diffs),
                                 "max_abs_diff_new_items": max(new_diffs) if new_diffs else None,
                                 "max_abs_diff_exact_items": max(exact_diffs) if exact_diffs else None}
        print(f"{name:45s} max |diff| {max(diffs):.2e}  mean {sum(diffs) / len(diffs):.2e}  "
              f"(new items {max(new_diffs):.2e}, exact items {max(exact_diffs):.2e})")
    # the case with the largest effect of the reviewer's reading, as an example
    sw2 = dict(CODE, den_power=2)
    k = max(range(len(cases)), key=lambda i: abs(reader_predict(cases[i][0], cases[i][1], sw2) - model_p[i]))
    res["example_largest_den_K2"] = {"case": k, "model_predict": model_p[k],
                                     "reader_code_switches": reader_predict(cases[k][0], cases[k][1], CODE),
                                     "reader_den_K2": reader_predict(cases[k][0], cases[k][1], sw2)}
    res["code_lines"] = {"kernel_K": "s = min(s, 1.0) ** q", "kernel_num": "num += s * g", "kernel_den": "den += s * h"}
    for key, needle in res["code_lines"].items():
        res["code_lines"][key] = {"text": needle, "line": next((i + 1 for i, l in enumerate(MODEL_SRC.splitlines())
                                                                 if l.strip() == needle), None)}
    res["aligned_reproduces_model"] = res["variants"]["code"]["max_abs_diff"] < 1e-9
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eq3_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("example:", json.dumps(res["example_largest_den_K2"]))
    print("code lines:", json.dumps(res["code_lines"]))
    return 0 if res["aligned_reproduces_model"] else 1


if __name__ == "__main__":
    sys.exit(main())
