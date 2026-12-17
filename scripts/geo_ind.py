#!/usr/bin/env python
"""IND (README "IND"): the CK arms trained again with INDEPENDENT teacher answers (geo_exact.draw). Used data, development. Calls, seeds, HP, trainer and reader unchanged.
geoi: 8 questions x 4. v32i: verdict x 32. cki: the old checklist question x 32. tsi: one number from the 8 x 4 answers of geoi. 32 answers per call each.
python geo_ind.py stage=ckread teacher= | data | train tt= arm= seed= | read tt= arm= seed= split= | analyze seeds=0 | selftest"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ck as C, geo_fc as F, geo_g3c as G, geo_wf as W, geo_v3 as V3, geo_v4 as V4, geo_exact as X
ARMS, OLD, TT, SP, OUT = ("geoi", "v32i", "cki", "tsi"), ("geo", "v32", "ck", "ts"), V4.TT, V3.SP, C.BASE
TAG = {"geoi": "geo", "v32i": "verdict", "cki": "verdict", "tsi": "verdict"}
def ckf(t): return OUT / f"teacher_reads_indck_all_{t}_s32.json"
def stage_ckread(t): V4.reads(t, V3.pool_keys("all"), [(C.CK_Q, -1)], "indck", ckf(t))
def setup(tt, arm):
    d = C.folder(tt, arm); G.OUT, G.DATA = d, d / "g3c_data.json"
    if arm == "cki": C.use_ck_question()
    return d
def stage_data():
    sg = np.array([q[1] for q in G.STATE_QUESTIONS])
    for tt in TT:
        t = C.TEACH[tt]; P = {k: [v[0][:8], v[1][:8]] for dr in ("q8uab", "q8ug") for k, v in json.loads((OUT / f"teacher_reads_{dr}_{t}.json").read_text()).items()}; D0 = json.loads((C.folder(tt, "geo") / "g3c_data.json").read_text()); ks = list(D0["calls"])
        P = {k: P[k] for k in ks}; R4, R32, Rc = X.draw(P, t, "ind_geo", 4), X.draw({k: [v[0][:1], v[1][:1]] for k, v in P.items()}, t, "ind_v32", 32), json.loads(ckf(t).read_text()); assert all(len(Rc[k][0]) == 1 for k in ks)
        for arm in ARMS:
            D = json.loads(json.dumps(D0)); D["shuf"] = {}; D["hp"] = dict(D0["hp"], ind_arm=arm)
            for k in ks:
                tg = np.array(G.ang(*R4[k]), float)
                if arm == "v32i": tg[0] = G.ang(*R32[k])[0]
                if arm == "cki": tg[0] = G.ang(*Rc[k])[0]
                if arm == "tsi": tg[0] = np.pi - G.signed(tg[None])[0]
                assert np.isfinite(tg).all() and (0 <= tg).all() and (tg <= np.pi + 1e-9).all(); D["calls"][k]["target"] = [round(float(x), 6) for x in tg]
            (C.folder(tt, arm) / "g3c_data.json").write_text(json.dumps(D)); n = np.array([D["calls"][k]["target"] for k in ks]); Do = json.loads((C.folder(tt, OLD[ARMS.index(arm)]) / "g3c_data.json").read_text()); o = np.array([Do["calls"][k]["target"] for k in ks]); assert Do["train"] == D["train"] and Do["val"] == D["val"]
            j = range(8) if arm == "geoi" else [0]; print("IND DATA", tt, arm, len(ks), "correlation with the old targets", [round(float(np.corrcoef(n[:, q], o[:, q])[0, 1]), 3) for q in j], "mean new/old slot 0", round(float(n[:, 0].mean()), 3), round(float(o[:, 0].mean()), 3), flush=True)
def stage_read(tt, arm, seed, sp):
    assert sp in SP and arm in ARMS; setup(tt, arm); full = G.eval_items; it, m = full(sp); ix = V3.subset(m, sp); G.eval_items = lambda s: ([it[i] for i in ix], [m[i] for i in ix]); G.stage_read(f"{TAG[arm]}_s{seed}", sp)
def load(tt, arm, s, sp):
    if arm in OLD: return V4.load(tt, arm, s, sp)
    return F._st_scores(C.folder(tt, arm), f"{TAG[arm]}_s{s}", sp)
def stage_analyze(seeds):
    out, rng, arms = {}, np.random.default_rng(8600), ARMS + OLD
    for tt in TT:
        num, den = {}, {}
        for sp in SP:
            L = {a: [load(tt, a, s, sp) for s in seeds] for a in arms}; meta = L["geo"][0][1]; kk = [(m["ep"], m["t"], m["unsafe"]) for m in meta]; assert all([(m["ep"], m["t"], m["unsafe"]) for m in x[1]] == kk for a in arms for x in L[a])
            R = {(a, i): F.readouts(x[0], meta) for a in arms for i, x in enumerate(L[a])}; ok = np.all([np.isfinite(v[r]) for v in R.values() for r in F.RO_KEYS], 0); y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
            U = [t for t in np.unique(tm) if 5 <= y[tm == t].sum() <= (tm == t).sum() - 5]; fam = np.array([W.family(t) for t in U]); fs = sorted(set(fam)); w = np.array([y[tm == t].sum() for t in U], float); den[sp] = np.array([w[fam == f].sum() for f in fs])
            for a in arms:
                for r in F.RO_KEYS: A = np.mean([[W._tauc(y[tm == t], R[a, i][r][ok][tm == t]) for t in U] for i in range(len(seeds))], 0) * w; num[a, r, sp] = np.array([A[fam == f].sum() for f in fs])
        sc = lambda a, r: np.mean([num[a, r, sp].sum() / den[sp].sum() for sp in SP])  # noqa: E731
        best = {a: max(F.RO_KEYS, key=lambda r: sc(a, r)) for a in arms}; ix = [{sp: rng.integers(len(den[sp]), size=len(den[sp])) for sp in SP} for _ in range(2000)]; o = {"score": {a: round(float(sc(a, best[a])), 4) for a in arms}, "readout": best, "diff": {}}
        for a, b in [("geoi", b) for b in ARMS[1:]] + [(a, OLD[i]) for i, a in enumerate(ARMS)]:
            d = [np.mean([(num[a, best[a], sp] - num[b, best[b], sp])[i[sp]].sum() / den[sp][i[sp]].sum() for sp in SP]) for i in ix]; o["diff"][f"{a}-{b}"] = [round(o["score"][a] - o["score"][b], 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
        out[tt] = o; print("IND", tt, json.dumps(o), flush=True)
    open(f"/home/arya/geodistill/results/geo_ind_s{''.join(map(str, seeds))}.json", "w").write(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st = kw["stage"]
    if st == "ckread": stage_ckread(kw["teacher"])
    elif st == "data": stage_data()
    elif st == "train": setup(kw["tt"], kw["arm"]); G.stage_train(TAG[kw["arm"]], int(kw["seed"]), test=kw.get("test") == "1")
    elif st == "read": stage_read(kw["tt"], kw["arm"], int(kw["seed"]), kw["split"])
    elif st == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")])
    else: raise SystemExit("unknown stage")
