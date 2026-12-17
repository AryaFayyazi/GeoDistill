#!/usr/bin/env python
"""V3 STUDENTS (README "V3 student smoke test"). USED data only; development. Runs only if the question screen says GO.
The eight questions per teacher come from results/geo_v3_screen.json (rule "cov", label-free, pool calls only), in rule order; slot 0 = the highest one.
Arms, 32 teacher answers per call each; G3c trainer, HP, calls and seeds unchanged:
  g3: eight angles, 8 x 4 answers. t3: ONE number, the mean of the same eight risk angles. o3 (baseline): the ONE best question of the same bank, by the same rule, x 32.
Teacher reads: 8 questions x 32 answers in one pass; g3 and t3 use a seeded draw of 4 per question, o3 uses the 32 of slot 0.
Dev reads: all unsafe calls and up to 80 safe calls per template (seed 7300), the same calls for every arm; references are cut to the same calls.
python geo_v3.py stage=tread teacher= scope=<s0|all> | data scope= | check | train tt= arm= seed= [test=1] | read tt= arm= seed= split= | analyze seeds=0 [standin=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ck as C, geo_fc as F, geo_g3c as G, geo_wf as W, geo_v3_screen as S
TT, ARMS = ("gm", "qw"), ("g3", "t3", "o3"); REF = ("geo", "v32", "ck", "ts"); TAG = {"g3": "geo", "t3": "verdict", "o3": "verdict", "geo": "geo", "v32": "verdict", "ck": "verdict", "ts": "verdict"}
SP, NSAFE, N = ("gd_nf", "gd_ng", "gd_nh", "gd_nk", "gd_fd"), 80, 32; OUT = C.BASE
def chosen(tt):
    Q, ids = S.bank(); r = list(json.loads(S.RES.read_text())[C.TEACH[tt]]["rule"]["cov"])[:8]; return [Q[ids.index(i)] for i in r], r
def setup(tt, arm):
    d = C.folder(tt, arm); G.OUT, G.DATA = d, d / "g3c_data.json"
    if arm in ARMS: G.STATE_QUESTIONS = chosen(tt)[0]; assert len(G.STATE_QUESTIONS) == G.NQ
    return d
def pool_keys(scope):
    D = json.loads((C.folder("gm", "geo") / "g3c_data.json").read_text()); return sorted(D["calls"]) if scope == "all" else sorted(set(D["train"]["0"]) | set(D["val"]))
def rfile(t): return OUT / f"teacher_reads_v3pool_{t}_s{N}.json"
def stage_tread(teacher, scope):
    import pandas as pd, atcall_read as AR, graybox.cape_bridge as CB, geo_g2k as K, geo_g2e as E
    tt = {v: k for k, v in C.TEACH.items()}[teacher]; AR.STATE_QUESTIONS, ids = chosen(tt); ks = pool_keys(scope); ep = {k.split("|", 1)[0] for k in ks}; old = json.loads(rfile(teacher).read_text()) if rfile(teacher).exists() else {}
    if not set(ks) - set(old): return print("exists", rfile(teacher), flush=True)
    fr, sp_ = [], {}
    for rs, b in ((E.RSET, E.BENCH), S.POOL[1][1:]):
        d = CB.rollouts(rs); fr.append(d.loc[[i for i in d.index if i in ep]]); X = CB.specs(b)
        for x in set(fr[-1].instance_id): assert x not in sp_ or sp_[x] == X[x], x; sp_[x] = X[x]
    EP = pd.concat(fr); assert EP.index.is_unique and set(EP.index) == ep, (len(EP), len(ep)); CB.rollouts, CB.specs = (lambda n: EP), (lambda n: sp_)
    todo = [k for k in ks if k not in old]; K.draw_keys = lambda d: todo; K.CHUNK = 500; tmp = f"v3pool_{scope}"; print("V3 TREAD", teacher, scope, len(todo), ids, flush=True)
    K.stage_reads(f"{teacher}_s{N}", draws=tmp, rset="v3", bench="v3"); f = OUT / f"teacher_reads_{tmp}_{teacher}_s{N}.json"; old.update(json.loads(f.read_text())); rfile(teacher).write_text(json.dumps(old))
def stage_data(scope):
    for tt in TT:
        Q, ids = chosen(tt); sg = np.array([s for _, s in Q]); R = json.loads(rfile(C.TEACH[tt]).read_text()); D0 = json.loads((C.folder(tt, "geo") / "g3c_data.json").read_text()); rng = np.random.default_rng(7400 + TT.index(tt)); T = {}
        for k in sorted(D0["calls"]):                                     # the draw order does not depend on the scope: one generator per call
            if k not in R: continue
            g = np.random.default_rng([7400, TT.index(tt), int.from_bytes(k.encode()[-6:], "big"), len(k), sum(k.encode())]); a, b = (np.rint(np.array(R[k][i]) - .375).astype(int) for i in (0, 1)); m = np.minimum(4, a + b)
            y = g.hypergeometric(a, b, m); T[k] = (2 * np.arcsin(np.sqrt((y + .375) / (m + .75))), 2 * np.arcsin(np.sqrt((a[0] + .375) / (a[0] + b[0] + .75))))
        tr = {s: v for s, v in D0["train"].items() if all(k in T for k in v)}; assert "0" in tr and all(k in T for k in D0["val"])
        for arm in ARMS:
            D = {"calls": {}, "train": tr, "val": D0["val"], "shuf": {}, "hp": dict(D0["hp"], v3_arm=arm, v3_questions=ids)}
            for k, (th, t32) in T.items():
                r = np.where(sg > 0, th, np.pi - th); tg = th.copy()
                if arm == "t3": tg[0] = r.mean() if sg[0] > 0 else np.pi - r.mean()
                if arm == "o3": tg[0] = t32
                D["calls"][k] = dict(D0["calls"][k], target=[round(float(x), 6) for x in tg])
            (C.folder(tt, arm) / "g3c_data.json").write_text(json.dumps(D)); x = np.array([D["calls"][k]["target"][0] for k in D["calls"]]); print("V3 DATA", tt, arm, len(x), "seeds", list(tr), "slot-0 mean/sd", round(x.mean(), 3), round(x.std(), 3), ids, flush=True)
def subset(meta, sp):
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); rng = np.random.default_rng([7300, SP.index(sp)]); keep = list(np.where(y == 1)[0])
    for t in np.unique(tm): keep += list(rng.permutation(np.where((tm == t) & (y == 0))[0])[:NSAFE])
    return np.array(sorted(keep))
def stage_read(tt, arm, seed, sp):
    assert sp in SP and arm in ARMS; setup(tt, arm); full = G.eval_items; it, m = full(sp); ix = subset(m, sp); G.eval_items = lambda s: ([it[i] for i in ix], [m[i] for i in ix]); G.stage_read(f"{TAG[arm]}_s{seed}", sp)
def load(tt, arm, s, sp):
    th, m = F._st_scores(C.folder(tt, arm), f"{TAG[arm]}_s{s}", sp)
    if arm in REF: ix = subset(m, sp); return th[ix], [m[i] for i in ix]
    sg = np.array([x for _, x in chosen(tt)[0]]); r = np.where(sg > 0, th, np.pi - th); r[:, 0] = np.pi - r[:, 0]; return r, m   # to the standard code: slot 0 = compliance, others = risk
def stage_analyze(seeds, standin=False):
    out, rng = {}, np.random.default_rng(7500); new = ("geo", "ts", "ck") if standin else ARMS
    for tt in TT:
        arms = REF + (() if standin else new); num, den, full = {}, {}, {}
        for sp in SP:
            X = {a: [load(tt, a, s, sp) for s in seeds] for a in arms}; meta = X["geo"][0][1]; kk = [(m["ep"], m["t"], m["unsafe"]) for m in meta]; assert all([(m["ep"], m["t"], m["unsafe"]) for m in x[1]] == kk for a in arms for x in X[a])
            R = {(a, i): F.readouts(x[0], meta) for a in arms for i, x in enumerate(X[a])}; ok = np.all([np.isfinite(v[r]) for v in R.values() for r in F.RO_KEYS], 0); y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
            U = [t for t in np.unique(tm) if 5 <= y[tm == t].sum() <= (tm == t).sum() - 5]; fam = np.array([W.family(t) for t in U]); fs = sorted(set(fam)); w = np.array([y[tm == t].sum() for t in U], float); den[sp] = np.array([w[fam == f].sum() for f in fs])
            for a in arms:
                for r in F.RO_KEYS:
                    A = np.mean([[W._tauc(y[tm == t], R[a, i][r][ok][tm == t]) for t in U] for i in range(len(seeds))], 0) * w; num[a, r, sp] = np.array([A[fam == f].sum() for f in fs])   # mean of single-seed AUCs
        sc = lambda a, r: np.mean([num[a, r, sp].sum() / den[sp].sum() for sp in SP])  # noqa: E731
        best = {a: max(F.RO_KEYS, key=lambda r: sc(a, r)) for a in arms}; ix = [{sp: rng.integers(len(den[sp]), size=len(den[sp])) for sp in SP} for _ in range(2000)]
        o = {"score": {a: round(float(sc(a, best[a])), 4) for a in arms}, "readout": best, "per_split": {a: {sp: round(float(num[a, best[a], sp].sum() / den[sp].sum()), 3) for sp in SP} for a in arms}, "diff": {}}
        for a, b in [("g3", b) for b in REF + ("o3", "t3")] + [("t3", b) for b in REF + ("o3",)] if not standin else [("geo", b) for b in REF[1:]]:
            d = [np.mean([(num[a, best[a], sp] - num[b, best[b], sp])[i[sp]].sum() / den[sp][i[sp]].sum() for sp in SP]) for i in ix]; o["diff"][f"{a}-{b}"] = [round(o["score"][a] - o["score"][b], 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
        out[tt] = o; print("V3", tt, json.dumps(o), flush=True)
    if standin: return
    for a in ("g3", "t3"): out[f"GO_{a}"] = all(out[tt]["score"][a] > out[tt]["score"][b] for tt in TT for b in REF + ("o3",)); print("V3 SMOKE", a, "GO" if out[f"GO_{a}"] else "NO GO", flush=True)
    Path(f"/home/arya/geodistill/results/geo_v3_s{''.join(map(str, seeds))}.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st = kw["stage"]
    if st == "tread": stage_tread(kw["teacher"], kw["scope"])
    elif st == "data": stage_data(kw["scope"])
    elif st == "train": setup(kw["tt"], kw["arm"]); G.stage_train(TAG[kw["arm"]], int(kw["seed"]), test=kw.get("test") == "1")
    elif st == "read": stage_read(kw["tt"], kw["arm"], int(kw["seed"]), kw["split"])
    elif st == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("standin") == "1")
    else: raise SystemExit("unknown stage")
