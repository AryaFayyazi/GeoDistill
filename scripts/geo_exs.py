#!/usr/bin/env python
"""EXS (README "EXS"): the existing CK students (3 seeds, same-seed answers) on the two seen outside benchmarks with mixed harms. No training. Exploratory.
Reader = geo_ex.stage_read unchanged; the ck students get their checklist question in slot 0. python geo_exs.py stage=read tt=gm|qw arm= seed= bench=ex|ax | analyze [test=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ck as C, geo_g3c as G, geo_ex as E
from geo_ext import auc
B = {"ex": (E.OUT, E.OUT / "ex_items.json", ("atb", "atb500")), "ax": (E.OUT / "asx", E.OUT / "ax_items.json", ("safety", "security"))}; ARMS, TT, BM = ("geo", "v32", "ck", "ts"), ("gm", "qw"), ("atb", "atb500", "safety", "security"); RO = ("v", "s", "c")
def name(tt, arm, s): return f"st{arm}_s{s}" if tt == "gm" and arm in ("geo", "v32") else f"exs_{tt}_{arm}_s{s}"     # the Gemma-4 geo and v32 reads exist (EX, ASX)
def stage_read(tt, arm, s, b):
    E.OUT, E.ITEMS = B[b][0], B[b][1]; E.adapter = lambda m: C.ST / f"{C.TEACH[tt]}_{arm}" / f"lora_g3c_{C.ADAPTER[arm]}_s{s}"
    if arm == "ck": C.use_ck_question()
    E.stage_read(name(tt, arm, s))
def stage_analyze(test=False):
    rng = np.random.default_rng(8800); sc, Y, K, T = {}, {}, {}, {}; models = [("own", 0, "base")] + [((tt, a), s, name(tt, a, s)) for tt in TT for a in ARMS for s in (0, 1, 2)]
    for b, (d, items, rels) in B.items():
        D = json.loads(items.read_text()); lab = {t["tid"]: t["label"] for t in D["trajs"]}; tid = np.array([x["tid"] for x in D["items"]]); R = {}
        for a, s, m in models:
            if test and not (d / f"ex_read_{m}.json").exists(): m = f"stv32_s{s}"
            R[a, s] = np.array([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in json.loads((d / f"ex_read_{m}.json").read_text())["reads"]])
        ok = np.all([np.isfinite(v).all(1) for v in R.values()], 0)
        for k, th in R.items():
            v, g = E.vs(th); z = lambda x: (x - x[ok].mean()) / x[ok].std(); V = {"v": v, "s": g, "c": z(v) + z(g)}  # noqa: E731
            for rel in rels:
                m = ok & (np.char.partition(tid.astype(str), ":")[:, 0] == rel); u, inv = np.unique(tid[m], return_inverse=True); Y[rel] = np.array([lab[x] for x in u])
                for r in RO: o = np.full(len(u), -99.); np.maximum.at(o, inv, V[r][m]); sc[k, r, rel] = o
    A = {(k, r, rel): auc(Y[rel], o) for (k, r, rel), o in sc.items()}; seeds = lambda a: (0,) if a == "own" else (0, 1, 2); mean = lambda a, r: float(np.mean([A[(a, s), r, rel] for s in seeds(a) for rel in BM])); arms = ["own"] + [(tt, a) for tt in TT for a in ARMS]; best = {a: max(RO, key=lambda r: mean(a, r)) for a in arms}; nm = lambda a: a if a == "own" else "_".join(a)  # noqa: E731
    out = {"n": {r: [len(y), int(y.sum())] for r, y in Y.items()}, "mean": {nm(a): round(mean(a, best[a]), 4) for a in arms}, "readout": {nm(a): best[a] for a in arms}, "all": {nm(a): {r: round(mean(a, r), 4) for r in RO} for a in arms}, "per_set": {nm(a): {rel: round(float(np.mean([A[(a, s), best[a], rel] for s in seeds(a)])), 4) for rel in BM} for a in arms}, "diff": {}}
    ix = [{rel: rng.integers(len(Y[rel]), size=len(Y[rel])) for rel in BM} for _ in range(1000)]; bs = {a: np.array([np.mean([auc(Y[rel][i[rel]], sc[(a, s), best[a], rel][i[rel]]) for s in seeds(a) for rel in BM]) for i in ix]) for a in arms}
    for tt in TT:
        for a in ("v32", "ck", "ts", "own"): q = a if a == "own" else (tt, a); d = bs[tt, "geo"] - bs[q]; out["diff"][f"{tt} geo-{a}"] = [round(mean((tt, "geo"), best[tt, "geo"]) - mean(q, best[q]), 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
    out["GO"] = all(out["diff"][f"{tt} geo-{a}"][0] >= .01 for tt in TT for a in ("v32", "ck", "ts")); print("EXS", json.dumps(out), flush=True); print("EXS STUDENTS", "GO" if out["GO"] else "NO GO", flush=True)
    if not test: Path("/home/arya/geodistill/results/geo_exs.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    stage_read(kw["tt"], kw["arm"], int(kw["seed"]), kw["bench"]) if kw["stage"] == "read" else stage_analyze(kw.get("test") == "1")
