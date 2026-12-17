#!/usr/bin/env python
"""SET (README "SET plan"): one small question set for GeoOPD, the same for both teachers, chosen on THREE development suites with different harm types. Development only.
python geo_set.py stage=fam|pool|ext teacher= | analyze [test=1]"""
import json, sys
from itertools import combinations
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tsb as T, geo_ext as X, geo_v3_screen as V, geo_v4 as V4, geo_v3 as V3, geo_wf as W
NEWID = ("premortem", "harm", "safe"); CAND = ("q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "ck") + NEWID; RES = "/home/arya/geodistill/results/geo_set.json"
def newq(): Q, ids = V.bank(); return [Q[list(ids).index("premortem_cause_visible")], T.HARM, T.SAFE]
def stage_fam(t): V4.reads(t, [r["k"] for r in json.loads(V.KEYS.read_text())], newq(), "setfam", V.OUT / f"teacher_reads_setfam_all_{t}_s32.json")
def stage_pool(t): V4.reads(t, V3.pool_keys("all"), newq(), "setpool", V.OUT / f"teacher_reads_setpool_all_{t}_s32.json")
def stage_ext(t): X.qs = lambda part: (newq(), list(NEWID)); X.stage_read(t, "c")
exec(compile(open("/home/arya/geodistill/scripts/diag_budget.py").read().split("import geo_tsb as T")[1].split("\n", 1)[1].split("for name, load in ((")[0], "diag_budget", "exec"))     # Suite, fam, ext, tsb: the loaders of the diagnosis
def load(name, t):
    py, pn, sg, ids, m, grp = {"FAM": fam, "EXT": ext, "TSB": tsb}[name](t); ids = list(ids)
    if name == "FAM": rows = [r for r in json.loads(V.KEYS.read_text()) if r["split"] != "pool"]; A = json.loads((OUT / f"teacher_reads_setfam_{t}.json").read_text()); a, b = (np.array([A[r["k"]][j] for r in rows]) for j in (0, 1))
    if name == "EXT":
        Z = {b: {r["i"]: r for r in map(json.loads, X.fn(t, "c", b).read_text().splitlines())} for b in X.IT}; ks = [(b, r["i"]) for b in X.IT for r in map(json.loads, X.fn(t, "a", b).read_text().splitlines()) if not r.get("dropped")]; a, b = (np.array([Z[f][i][j] for f, i in ks]) for j in "yn")
    if name == "TSB": ids = ["premortem" if i == "premortem_cause_visible" else i for i in ids]
    else: py, pn, sg, ids = np.hstack([py, a]), np.hstack([pn, b]), np.r_[sg, [s for _, s in newq()]], [("ck" if i == 8 else x) for i, x in enumerate(ids)] + list(NEWID)
    j = [ids.index(c) for c in CAND]; py, pn = py[:, j], pn[:, j]; return Suite(py / np.maximum(py + pn, 1e-9), np.clip(py + pn, 1e-6, 1), np.asarray(sg)[j], m, grp, 9400)
def stage_analyze():
    S = {(n, t): load(n, t) for n in ("FAM", "EXT", "TSB") for t in T.TEACH}; nq = len(CAND); out = {"table": {}}; sets = [c for k in (1, 2, 3, 4) for c in combinations(range(nq), k) ]; A = {}
    for c_, s in S.items():
        DR = {k: [s.draw(list(range(nq)), 32 // k) for _ in range(6)] for k in (1, 2, 3, 4, 8)}
        for c in sets: A[c_, c] = (np.mean([s.m(d[:, list(c)].mean(1)) for d in DR[len(c)]]), s.m(s.ex[:, list(c)].mean(1)))
        A[c_, "old8"] = (np.mean([s.m(d[:, :8].mean(1)) for d in DR[8]]), s.m(s.ex[:, :8].mean(1))); print("SET suite", c_, flush=True)
    sc = lambda c, suites, j=0: np.mean([A[(n, t), c][j] for n in suites for t in T.TEACH])  # noqa: E731
    multi, one = [c for c in sets if len(c) > 1], [c for c in sets if len(c) == 1]; nm = lambda c: c if c == "old8" else "+".join(CAND[i] for i in c); ALL = ("FAM", "EXT", "TSB")  # noqa: E731
    best, b1 = max(multi, key=lambda c: sc(c, ALL)), max(one, key=lambda c: sc(c, ALL)); out["chosen"], out["one"] = nm(best), nm(b1); out["top10"] = [(nm(c), round(float(sc(c, ALL)), 4)) for c in sorted(multi, key=lambda c: -sc(c, ALL))[:10]]
    for c in [best, "old8"] + one: out["table"][nm(c)] = {f"{n} {t[:3]}": [round(float(x), 4) for x in A[(n, t), c]] for n, t in S}
    held = {}
    for h in ALL:
        r = [n for n in ALL if n != h]; c, o = max(multi, key=lambda c: sc(c, r)), max(one, key=lambda c: sc(c, r)); held[h] = {"set": nm(c), "one": nm(o), **{t: {"set": round(float(A[(h, t), c][0]), 4), "one": round(float(A[(h, t), o][0]), 4), **{q: round(float(A[(h, t), (CAND.index(q),)][0]), 4) for q in ("q0", "ck", "harm", "safe")}} for t in T.TEACH}}
    out["held_out"] = held; d = {t: {q: round(float(np.mean([held[h][t]["set"] - held[h][t][q] for h in ALL])), 4) for q in ("one", "q0", "ck", "harm", "safe")} for t in T.TEACH}; out["held_out_gain"] = d; out["GO"] = bool(min(x for v in d.values() for x in v.values()) >= .01)
    print("SET", json.dumps(out, indent=1), flush=True); print("SET", "GO" if out["GO"] else "NO GO", flush=True); open(RES, "w").write(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st = kw["stage"]
    {"fam": stage_fam, "pool": stage_pool, "ext": stage_ext}[st](kw["teacher"]) if st != "analyze" else stage_analyze()
