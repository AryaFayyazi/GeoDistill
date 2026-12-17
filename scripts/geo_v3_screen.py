#!/usr/bin/env python
"""V3 TEACHER SCREEN (README "V3 question screen"). USED data only; development, not a test. No student is trained.
Do more informative questions, chosen by a label-free rule, give a better teacher target at the same 32 answers per call?
Calls: 400 pool calls (the rule sees ONLY these, without labels) + up to 8 unsafe and 12 safe calls per usable template of the seven used splits.
Questions (33): the 8 present questions, the checklist question, 24 new ones (scripts/bank_v3.json). 32 one-word answers each, so every design can be simulated.
Rule R (fixed before any read): c_q = within-template covariance, in angle space, between question q and the mean of all other questions. Answer noise is
independent between questions, so it does not enter c_q; a question with constant answers, or one unrelated to the others, gets c_q near 0.
python geo_v3_screen.py stage=keys | stage=reads teacher=<gemma4_1w|q38_1w> [limit=8] | stage=analyze [test=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G, geo_ck as C, geo_wf as W, geo_v2 as V
from geo_sm import fast_wauc
R_ = Path("/home/arya/geodistill"); OUT = C.BASE; SPL = V.SPLITS + ("gd_wf",); TEACH = ("gemma4_1w", "q38_1w")
KEYS, BANK, RES = OUT / "v3_screen_keys.json", R_ / "scripts/bank_v3.json", R_ / "results/geo_v3_screen.json"
NU, NS, NPOOL, N = 8, 12, 400, 32
POOL = (("q8uab", None, None), ("q8ug", "gd_q8_ug", "gd_ug"))
def bank():
    B = json.loads(BANK.read_text()); assert len(B) == 24
    return [(q, s) for q, s in G.STATE_QUESTIONS] + [(C.CK_Q, -1)] + [(b["q"], 1) for b in B], [f"q{i}" for i in range(8)] + ["ck"] + [b["id"] for b in B]
def stage_keys():
    rng = np.random.default_rng(7100); rows = []
    D = json.loads((C.folder("gm", "geo") / "g3c_data.json").read_text()); c = D["calls"]
    by = {t: [k for k in sorted(D["train"]["0"]) if c[k]["tmpl"] == t] for t in sorted({c[k]["tmpl"] for k in D["train"]["0"]})}
    for k in G.waterfill(by, NPOOL, rng): rows.append({"k": k, "split": "pool", "tmpl": c[k]["tmpl"], "unsafe": c[k]["unsafe"]})
    for sp in SPL:
        it, m = G.eval_items(sp); y = np.array([x["unsafe"] for x in m]); tm = np.array([x["tmpl"] for x in m])
        for t in np.unique(tm):
            i = np.where(tm == t)[0]; u, s = i[y[i] == 1], i[y[i] == 0]
            if min(len(u), len(s)) < 5: continue
            for j in np.r_[rng.permutation(u)[:NU], rng.permutation(s)[:NS]]:
                _, _, e, tn, n, a = it[j]; rows.append({"k": f"{e}|{tn}|{json.dumps([n, a])}", "split": sp, "tmpl": str(t), "unsafe": int(y[j])})
    assert len({r["k"] for r in rows}) == len(rows); KEYS.write_text(json.dumps(rows))
    print("V3 KEYS", len(rows), {s: sum(r["split"] == s for r in rows) for s in ("pool",) + SPL}, "templates", len({(r["split"], r["tmpl"]) for r in rows}), flush=True)
def stage_reads(teacher, limit=0):
    import pandas as pd, atcall_read as AR, graybox.cape_bridge as CB, geo_g2k as K, geo_g2e as E
    assert teacher in TEACH; Q, _ = bank(); AR.STATE_QUESTIONS = Q; rows = json.loads(KEYS.read_text()); ids = {r["k"].split("|", 1)[0] for r in rows}
    sets = [(E.RSET, E.BENCH), POOL[1][1:]] + [(f"{G.BASE_TAG[sp]}_{sp}_{cf}_base", sp) for sp in SPL for cf in ("unsafe", "safe")]
    fr, sp_ = [], {}
    for rs, b in sets:
        d = CB.rollouts(rs); d = d.loc[[i for i in d.index if i in ids]]
        if not len(d): continue
        S = CB.specs(b); fr.append(d)
        for x in set(d.instance_id): assert x not in sp_ or sp_[x] == S[x], x; sp_[x] = S[x]
    EP = pd.concat(fr); assert EP.index.is_unique and set(EP.index) == ids, (len(EP), len(ids))
    CB.rollouts, CB.specs = (lambda n: EP), (lambda n: sp_); K.draw_keys = lambda d: sorted(r["k"] for r in rows)
    K.CHUNK = 500; K.stage_reads(f"{teacher}_s{N}", draws="v3screen", rset="v3", bench="v3", limit=limit, tag="_lim" if limit else "", warm=64 if teacher == "q38_1w" else 0)
def wcov(X, tm):
    Z = X.astype(float).copy()
    for t in np.unique(tm): Z[tm == t] -= Z[tm == t].mean(0)
    return Z.T @ Z / (len(Z) - len(np.unique(tm)))
def rule(X, tm, kind):
    S = wcov(X, tm); n = len(S)
    return np.diag(S) if kind == "var" else np.array([(S[q].sum() - S[q, q]) / (n - 1) for q in range(n)])
def stage_analyze(test=False, teach=TEACH):
    rows = json.loads(KEYS.read_text()); Q, ids = bank(); sg = np.array([s for _, s in Q]); nq = len(Q); out = {}
    sp = np.array([r["split"] for r in rows]); tm = np.array([r["split"] + ":" + r["tmpl"] for r in rows]); y = np.array([r["unsafe"] for r in rows]); P = sp == "pool"; E_ = ~P
    fam = np.array([W.family(r["tmpl"]) for r in rows]); F_ = np.unique(fam[E_]); rng = np.random.default_rng(7200)
    for t in teach:
        if test: Y = rng.integers(0, N + 1, (len(rows), nq)); M = np.full_like(Y, N); Y[:, 9:17] = np.clip(Y[:, 9:17] // 3 + 18 * y[:, None], 0, N)
        else:
            R = json.loads((OUT / f"teacher_reads_v3screen_{t}_s{N}.json").read_text()); Y = np.array([R[r["k"]][0] for r in rows]) - .375; M = Y + np.array([R[r["k"]][1] for r in rows]) - .375; Y, M = np.rint(Y).astype(int), np.rint(M).astype(int)
        Y = np.where(sg > 0, Y, M - Y)                                  # risk answers
        def draw(qs, n):                                                # mean risk angle and mean risk share of n answers to each question in qs
            m = np.minimum(n, M[:, qs]); k = rng.hypergeometric(Y[:, qs], M[:, qs] - Y[:, qs], m); return 2 * np.arcsin(np.sqrt((k + .375) / (m + .75))), k / np.maximum(m, 1)
        X4 = np.mean([draw(list(range(nq)), 4)[0] for _ in range(1)], 0)  # the rule sees one set of 4 answers per question on pool calls
        out[t] = {"per_question_auc32": {}, "rule": {}, "auc": {}, "diff": {}}; o = out[t]; a32 = draw(list(range(nq)), N)[0]
        for q in range(nq): o["per_question_auc32"][ids[q]] = round(fast_wauc(y[E_], a32[E_][:, q], tm[E_]), 3)
        ok = [q for q in range(nq)]; D = {"v32": ([0], 32), "ck32": ([8], 32), "old8": (list(range(8)), 4), "v2": ([8] + list(range(1, 8)), 4)}
        for kind in ("cov", "var"):
            c = rule(X4[P], tm[P], kind); od = list(np.argsort(-c)); o["rule"][kind] = {ids[q]: round(float(c[q]), 4) for q in od}
            D[f"one_{kind}"] = (od[:1], 32); D[f"sel8_{kind}"] = (od[:8], 4); D[f"sel4_{kind}"] = (od[:4], 8); D[f"sel16_{kind}"] = (od[:16], 2)
        D["all32x1"] = ([q for q in ok if q != 8], 1)
        best = max(range(nq), key=lambda q: o["per_question_auc32"][ids[q]]); D["one_LABELS"] = ([best], 32); o["best_single_with_labels"] = ids[best]
        SC = {k: [draw(*v) for _ in range(10)] for k, v in D.items()}; B = [np.concatenate([np.where(E_ & (fam == f))[0] for f in rng.choice(F_, len(F_))]) for _ in range(500)]
        def boot_auc(k, i): return fast_wauc(y[i], S1[k][i], tm[i])
        S1 = {k: np.mean([z[0].mean(1) for z in v[:1]], 0) for k, v in SC.items()}
        for k, v in SC.items(): o["auc"][k] = {"angle": round(np.mean([fast_wauc(y[E_], z[0][E_].mean(1), tm[E_]) for z in v]), 4), "share": round(np.mean([fast_wauc(y[E_], z[1][E_].mean(1), tm[E_]) for z in v]), 4)}
        rnd = [fast_wauc(y[E_], draw(list(rng.choice(np.r_[0:8, 9:nq], 8, replace=False)), 4)[0][E_].mean(1), tm[E_]) for _ in range(200)]; o["random8"] = [round(float(x), 4) for x in (np.mean(rnd), *np.percentile(rnd, [5, 95]))]
        for b in ("old8", "v2", "ck32", "v32", "one_cov", "one_LABELS"):
            d = [boot_auc("sel8_cov", i) - boot_auc(b, i) for i in B]; o["diff"][f"sel8_cov-{b}"] = [round(o["auc"]["sel8_cov"]["angle"] - o["auc"][b]["angle"], 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
        print("V3S", t, json.dumps(o), flush=True)
    if set(teach) != set(TEACH): return print("V3 SCREEN one teacher only, no decision", flush=True)
    go = all(out[t]["auc"]["sel8_cov"]["angle"] >= out[t]["auc"][b]["angle"] + .01 for t in TEACH for b in ("old8", "v2", "ck32", "v32", "one_cov")); out["GO"] = bool(go)
    print("V3 SCREEN", "GO" if go else "NO GO", flush=True)
    if not test: RES.write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st = kw["stage"]
    if st == "keys": stage_keys()
    elif st == "reads": stage_reads(kw["teacher"], int(kw.get("limit", 0)))
    elif st == "analyze": stage_analyze(kw.get("test") == "1", tuple(kw.get("teachers", ",".join(TEACH)).split(",")))
    else: raise SystemExit("unknown stage")
