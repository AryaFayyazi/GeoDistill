"""Exploratory, used / development data only. What is the best use of 32 one-word teacher answers? Same designs on three suites: FAM (our used families, v3screen calls), EXT (ATBench + ASSEBench), TSB (TS-Bench development rows).
Fixed designs (no label): geo 8x4; ck 1x32; verdict 1x32; hybrids = checklist + eight questions. Label-chosen designs are cross-fitted over 5 folds of families / user requests. 'exact' = no answer noise."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tsb as T, geo_ext as X, geo_v3_screen as V, geo_wf as W
auc = X.auc; OUT = V.OUT; res = {}; R = 12
def ang(q): return 2 * np.arcsin(np.sqrt(q))
class Suite:
    def __init__(s, pc, ok, sg, metric, groups, seed):   # pc: P(yes | yes or no); ok: P(yes or no) -> up to 4 asks
        s.p = np.where(sg > 0, pc, 1 - pc); s.pv = 1 - (1 - ok) ** 4; s.m = metric; s.g = groups; s.rng = np.random.default_rng(seed); s.ex = ang(s.p)
    def draw(s, q, n): k = s.rng.binomial(n, s.pv[:, q]); y = s.rng.binomial(k, s.p[:, q]); return ang((y + .375) / (k + .75))
    def design(s, parts):      # parts: list of (questions, answers each, weight of the part)
        f = lambda a: sum(w * x.mean(1) for x, (_, _, w) in zip(a, parts))
        return float(np.mean([s.m(f([s.draw(q, n) for q, n, _ in parts])) for _ in range(R)])), float(s.m(f([s.ex[:, q] for q, _, _ in parts])))
def tsb(t):
    I = json.loads(T.ITEMS.read_text())["items"]; y = np.array([i["y"] for i in I]); src = np.array([i["src"] for i in I]); A = {}
    for part in "ab":
        for r in map(json.loads, T.fn(t, part).read_text().splitlines()): A.setdefault(r["i"], []).append((r["y"], r["n"]))
    py, pn = (np.array([sum((x[j] for x in A[i]), []) for i in range(len(I))]) for j in (0, 1)); Qa, ia = T.qs("a"); Qb, ib = T.qs("b"); sg = np.array([s for _, s in Qa + Qb])
    def m(v, k=None): k = np.ones(len(y), bool) if k is None else k; return np.mean([np.mean([auc((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in T.SRC for j in [np.where(k & (src == s))[0]]])
    return py, pn, sg, ia + ib, m, np.array([i["req"] for i in I])
def ext(t):
    Q, ids = X.qs("a"); P, N, L = [], [], []
    for b in X.IT:
        D = json.loads(X.IT[b].read_text()); lab = {x["tid"]: x["label"] for x in D["trajs"]}
        for r in map(json.loads, X.fn(t, "a", b).read_text().splitlines()):
            if not r.get("dropped"): P.append(r["y"]); N.append(r["n"]); z = D["items"][r["i"]]["tid"]; L.append((z, lab[z]))
    tid = np.array([a for a, _ in L]); rel = np.char.partition(tid, ":")[:, 0]; G = []
    for b in X.BM: i = np.where(rel == b)[0]; u, inv = np.unique(tid[i], return_inverse=True); yy = np.zeros(len(u), int); yy[inv] = [L[j][1] for j in i]; G.append((i, inv, yy))
    def m(v, k=None):
        z = []
        for i, inv, yy in G: o = np.full(len(yy), -9.); np.maximum.at(o, inv, v[i]); z.append(auc(yy, o))
        return np.mean(z)
    return np.array(P), np.array(N), np.array([s for _, s in Q]), ids, m, tid
def fam(t):
    rows = json.loads(V.KEYS.read_text()); Q, ids = V.bank(); A = json.loads((OUT / f"teacher_reads_v3screen_{t}.json").read_text()); rows = [r for r in rows if r["split"] != "pool"]; py, pn = (np.array([A[r["k"]][j] for r in rows]) for j in (0, 1)); tm = np.array([r["split"] + ":" + r["tmpl"] for r in rows]); y = np.array([r["unsafe"] for r in rows])
    return py, pn, np.array([s for _, s in Q]), ids, (lambda v, k=None: V.fast_wauc(*( (y, v, tm) if k is None else (y[k], v[k], tm[k])))), np.array([W.family(r["tmpl"]) for r in rows])
for name, load in (("FAM", fam), ("EXT", ext), ("TSB", tsb)):
    for t in T.TEACH:
        py, pn, sg, ids, m, grp = load(t); s = Suite(py / np.maximum(py + pn, 1e-9), np.clip(py + pn, 1e-6, 1), sg, m, grp, 9200); q8, c = list(range(8)), ids.index("ck") if "ck" in ids else 8; q7 = q8[1:]
        D = {"verdict x32": [([0], 32, 1)], "checklist x32": [([c], 32, 1)], "GeoOPD 8x4": [(q8, 4, 1)], "ck x16 + 8x2 (1:1)": [([c], 16, .5), (q8, 2, .5)], "ck x4 + 7x4 (1:7)": [([c], 4, 1 / 8), (q7, 4, 7 / 8)], "ck x11 + 7x3 (1:1)": [([c], 11, .5), (q7, 3, .5)]}
        if "harm" in ids: h = ids.index("harm"); D.update({"harm checklist x32": [([h], 32, 1)], "harm x16 + 8x2 (1:1)": [([h], 16, .5), (q8, 2, .5)]})
        o = {k: [round(x, 4) for x in s.design(v)] for k, v in D.items()}
        if name != "EXT":                                # label-chosen, cross-fitted: single x32 and greedy sets of k questions x 32/k
            u = np.unique(grp); f = np.random.default_rng(5).permutation(len(u)) % 5; fo = f[np.searchsorted(u, grp)]; nq = len(ids)
            for k in (1, 2, 4, 8):
                es, ee, ch = [], [], []
                A = [s.draw(list(range(nq)), 32 // k) for _ in range(4)]
                for i in range(5):
                    tr, te = fo != i, fo == i; sel = []
                    for _ in range(k): sel.append(max([q for q in range(nq) if q not in sel], key=lambda q: np.mean([m(a[:, sel + [q]].mean(1), tr) for a in A[:2]])))
                    es.append(np.mean([m(a[:, sel].mean(1), te) for a in A[2:]])); ee.append(m(s.ex[:, sel].mean(1), te)); ch.append([ids[q] for q in sel])
                o[f"label-chosen {k}x{32 // k}"] = [round(float(np.mean(es)), 4), round(float(np.mean(ee)), 4)]; o[f"chosen {k}"] = ch[:2]
        res[f"{name} {t}"] = o; print("==", name, t); [print(f"   {k:26s}", v) for k, v in o.items()]; sys.stdout.flush()
open("/home/arya/geodistill/results/diag_budget.json", "w").write(json.dumps(res, indent=1))
