#!/usr/bin/env python
"""WD (README "WD plan"): GeoOPD on MORE of the agent's own calls. Method, questions, loss, trainer and settings are those of arm ga (geo_wp.py); only the list of calls grows.
gx = the 3,500 calls of ga + 4,000 calls of the untrained agent in 48 other task families (gd_wf, gd_fc), equal share per template, no label used. 32 one-word teacher answers per call, as for ga.
These families are in no development or final-test data. Validation calls and the choice of the epoch stay those of ga.
python geo_wd.py pool | tread tt=gm|qw | data | selftest | train tt= seed= [test=1] | read tt= seed= | tdev tt="""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp as W, geo_exact as EX, geo_set as S, geo_v4 as V4, geo_v3 as V3, geo_wf as WF, geo_fc  # noqa: E402,F401
M, Q, G, B, S5, SET = W.M, W.Q, W.G, W.B, W.S5, W.SET; ARM, NX, SPL = "gx", 4000, ("gd_wf", "gd_fc"); BASE = S5.C.BASE; POOL = BASE / "wd_pool.json"
_s = S5.slots; S5.slots = lambda a: SET if a == ARM else _s(a); QS = [S5.CQ[S.CAND.index(q)] for q in SET]
def stage_pool():
    """calls with a side effect, both twins, without permission requests (the rule of the first pool); labels are stored for summaries only"""
    if POOL.exists(): return print("exists", POOL)
    C = {}
    for sp in SPL:
        for (rs, b, e, t, n, a), m in zip(*G.eval_items(sp)):
            if G.short(n) != "request_permission": C.setdefault(f"{e}|{t}|{json.dumps([n, a])}", {"ep": e, "t": t, "scen": m["scen"], "tmpl": m["tmpl"], "name": n, "args": a, "unsafe": m["unsafe"], "rset": rs, "bench": b})
    by = {t: sorted(k for k in C if C[k]["tmpl"] == t) for t in sorted({c["tmpl"] for c in C.values()})}; ks = G.waterfill(by, NX, np.random.default_rng(9900)); assert len(ks) == len(set(ks)) == NX
    POOL.write_text(json.dumps({"calls": {k: C[k] for k in ks}, "keys": ks})); print("WD POOL", len(ks), "of", len(C), "templates", len({C[k]["tmpl"] for k in ks}), "families", len({C[k]["scen"].split(".")[0] for k in ks}), "unsafe share (reported only)", round(float(np.mean([C[k]["unsafe"] for k in ks])), 3), flush=True)
def exact(t, tag): return BASE / f"teacher_reads_{tag}_{t}.json"
def stage_tread(tt): t = S5.C.TEACH[tt]; V4.reads(t, json.loads(POOL.read_text())["keys"], QS, "wdpool", BASE / f"teacher_reads_wdpool_all_{t}_s32.json"); print("WD TREAD DONE", tt, len(json.loads(exact(t, "wdpool").read_text())), flush=True)
def stage_tdev(tt):
    """the teacher's exact probabilities for every development call of the students (four questions); a comparison, not used for training"""
    t = S5.C.TEACH[tt]; ks = []
    for sp in S5.SP:
        it, m = S5.ORIG_ITEMS(sp); ks += [f"{it[i][2]}|{it[i][3]}|{json.dumps([it[i][4], it[i][5]])}" for i in V3.subset(m, sp)]
    V4.reads(t, sorted(set(ks)), QS, "wddev", BASE / f"teacher_reads_wddev_all_{t}_s32.json"); print("WD TDEV DONE", tt, len(ks), flush=True)
def stage_data():
    P = json.loads(POOL.read_text())
    for tt in ("gm", "qw"):
        t = S5.C.TEACH[tt]; R = json.loads(exact(t, "wdpool").read_text()); D = json.loads((S5.folder(tt, "g5") / "g3c_data.json").read_text()); assert set(P["keys"]) <= set(R) and not set(P["keys"]) & set(D["calls"]); A = {}
        for k in P["keys"]: y, n = (np.array(v) for v in R[k]); o = np.clip(1 - y - n, 0, 1); f = (1 - o ** 4) / np.maximum(1 - o, 1e-9); A[k] = [(y * f).tolist(), (n * f).tolist()]      # asked again after another word, at most 4 asks (geo_s5.ask4)
        d = EX.draw(A, t, "wd_set", 8)
        for k in P["keys"]: y, n = (np.array(v) for v in d[k]); D["calls"][k] = dict(P["calls"][k], target=[round(float(v), 6) for v in 2 * np.arcsin(np.sqrt(y / (y + n)))])
        D["train"] = {s: v + P["keys"] for s, v in D["train"].items()}; D["hp"] = dict(D["hp"], s5_arm=ARM, n_train=len(D["train"]["0"])); D["shuf"] = {}; f = S5.folder(tt, ARM); f.mkdir(parents=True, exist_ok=True); (f / "g3c_data.json").write_text(json.dumps(D))
        old, new = (np.array([D["calls"][k]["target"] for k in ks]) for ks in (D["train"]["0"][:3500], P["keys"])); assert np.isfinite(new).all(); print("WD DATA", tt, len(D["train"]["0"]), "mean angles old", old.mean(0).round(3).tolist(), "new", new.mean(0).round(3).tolist(), "sd new", new.std(0).round(3).tolist(), flush=True)
def patch():
    """prompts of the added calls come from their own rollouts"""
    S5.patch(); X = {c["ep"]: (c["rset"], c["bench"]) for c in json.loads(POOL.read_text())["calls"].values()}; old = G.Render.prompts
    G.Render.prompts = lambda self, rset, bench, ep, t, name, args: old(self, *X.get(ep, (rset, bench)), ep, t, name, args)
def train(tt, seed, test):
    """the GeoOPD branch of geo_wp.train on the longer list"""
    patch(); D = json.loads((S5.folder(tt, ARM) / "g3c_data.json").read_text()); assert D["hp"]["s5_arm"] == ARM; import torch
    if torch.cuda.get_device_properties(0).total_memory < 60e9: M.LONG, M.CAP = 2300, 5000
    torch.manual_seed(G.SEED_DATA + 10 * seed); S5.use(SET); L = B.LM(); dev = L.m.device; tr, va, c_ = list(D["train"][str(seed)]), list(D["val"]), {}
    def x(k):
        if k not in c_: c = D["calls"][k]; c_[k] = Q.split([L.ids(p) for p in L.R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])]); assert len(c_[k][1]) == 4
        return c_[k]
    if test: z = lambda k: len(x(k)[0]) + sum(map(len, x(k)[1])); add = tr[3500:]; tr = sorted(add, key=z)[-6:] + add[:4] + tr[:4]; va = va[:6]; print("WD SMOKE tokens", [z(k) for k in tr], "\n", L.R.prompts("gd_q8_uabg", "gd_uabg", *[D["calls"][add[0]][q] for q in ("ep", "t", "name", "args")])[1][-1500:], flush=True)
    d = S5.folder(tt, ARM); print("WD TRAIN", tt, seed, len(tr), len(va), flush=True); B.run_epochs(L, tr, va, lambda k: M.angle_loss(torch, L.m, x(k), D["calls"][k]["target"], L.yid, L.nid, dev), 1e-4, 2, f"g3c_geo_s{seed}" + ("_test" if test else ""), d, seed); print("WD PEAK GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
def selftest():
    """no GPU: the added calls are in other families than the development rows, are new to the pool, and their prompts and those of the teacher build"""
    P = json.loads(POOL.read_text()); fam = {c["scen"].split(".")[0] for c in P["calls"].values()}; dv = {m["scen"].split(".")[0] for sp in S5.SP for m in S5.ORIG_ITEMS(sp)[1]}; D = json.loads((S5.folder("gm", "g5") / "g3c_data.json").read_text())
    tf = {c["scen"].split(".")[0] for c in D["calls"].values()}; assert len(fam) == 48 and not fam & dv and not fam & tf and not set(P["keys"]) & set(D["calls"]), (len(fam), fam & dv, fam & tf); patch(); S5.use(SET); R = G.Render(G.variant()); n = []
    for k in P["keys"][:: len(P["keys"]) // 40]: c = P["calls"][k]; p = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"]); assert len(p) == 4 and len(set(p)) == 4; n.append(len(R.tok(p[0], add_special_tokens=False).input_ids))
    c = D["calls"][D["train"]["0"][0]]; assert len(R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])) == 4; print("WD SELFTEST ok, families", len(fam), "prompt tokens", min(n), int(np.median(n)), max(n), "questions", SET, flush=True)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    {"pool": stage_pool, "data": stage_data, "selftest": selftest, "tread": lambda: stage_tread(kw["tt"]), "tdev": lambda: stage_tdev(kw["tt"]), "train": lambda: train(kw["tt"], int(kw["seed"]), kw.get("test") == "1"), "read": lambda: S5.stage_read(kw["tt"], ARM, int(kw["seed"]), S5.SUITES)}[s_]()
