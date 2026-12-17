#!/usr/bin/env python
"""S5 (README "S5 plan"): students of the small question set, trained on a pool with mixed harms. Development.
Arms, 32 teacher answers per call each: g5 = K questions x 32/K, K angles; t5 = one number (mean risk angle of the same answers) on the verdict question; q4 = the best single question on our families x 32; g8 = the eight original questions x 4 (reported, not in the rule); ck, harm, v32 = checklist, harm checklist, verdict x 32.
Pool (same calls for every arm): 2,000 on-policy calls of our pool + 1,500 TS-Bench development rows, no label used. Evaluation: FAM (five used splits, V3 subset), EXT, the TS-Bench development rows of other user requests.
python geo_s5.py stage=data | train tt= arm= seed= [test=1] | read tt= arm= seed= suite= | analyze seeds=0 [test=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_set as S, geo_tsb as T, geo_ext as X, geo_ck as C, geo_g3c as G, geo_ex as E, geo_v3 as V3, geo_v3_screen as V, geo_v4 as V4, geo_exact as EX, geo_wf as W
TT, ARMS, SP = ("gm", "qw"), ("g5", "t5", "q4", "ck", "harm", "v32", "g8"), V3.SP; ORIG = G.Render.prompts; ORIG_ITEMS = G.eval_items
SUITES = tuple(SP) + ("ex", "ax", "tsb"); NP, NT, NV = 2000, 1500, 200; RES = "/home/arya/geodistill/results/geo_s5"
def cand():
    Q, ids = V.bank(); q = {f"q{i}": Q[i] for i in range(8)}; q["ck"] = Q[8]; q.update(zip(S.NEWID, S.newq())); return [q[c] for c in S.CAND]
CQ = cand()      # read once, before any change of the question list
def chosen(): r = json.loads(Path(S.RES).read_text()); return r["chosen"].split("+"), r["one"]
def slots(arm): st, one = chosen(); return {"g5": st, "t5": ["q0"], "q4": ["q4"], "g8": [f"q{i}" for i in range(8)], "ck": ["ck"], "harm": ["harm"], "v32": ["q0"]}[arm]
def use(names): Q = CQ; G.STATE_QUESTIONS = [Q[S.CAND.index(n)] for n in names]; G.NQ = len(names)
def folder(tt, arm): return C.folder(tt, "s5" + arm)
def tsb_items(): return json.loads(T.ITEMS.read_text())["items"]
def tsb_split():
    """split of the development rows by user request (the released train and validation rows share requests): 35% of the requests for evaluation, the rest for the pool"""
    import hashlib
    I = tsb_items(); e = [int(hashlib.sha256(("s5|" + x["req"]).encode()).hexdigest(), 16) % 100 < 35 for x in I]; return I, [i for i, v in enumerate(e) if not v], [i for i, v in enumerate(e) if v]
def patch():
    I = {x["tid"]: x for x in tsb_items()}
    def prompts(self, rset, bench, ep, t, name, args): return E.prompts(self.tok, I[ep[4:]]) if str(ep).startswith("tsb:") else ORIG(self, rset, bench, ep, t, name, args)
    G.Render.prompts = prompts
def answers(t):
    """exact probabilities of the 12 candidate questions for the pool calls and the TS-Bench rows -> {key: (py, pn)}"""
    O = G_OUT; P = {k: v for dr in ("q8uab", "q8ug") for k, v in json.loads((O / f"teacher_reads_{dr}_{t}.json").read_text()).items()}; c, n = json.loads((O / f"teacher_reads_indck_{t}.json").read_text()), json.loads((O / f"teacher_reads_setpool_{t}.json").read_text())
    R = {k: tuple(list(P[k][j][:8]) + list(c[k][j][:1]) + list(n[k][j][:3]) for j in (0, 1)) for k in n if k in P and k in c}; ia, ib = T.qs("a")[1], T.qs("b")[1]; I = tsb_items(); A = {}
    for part, ids in (("a", ia), ("b", ib)):
        for r in map(json.loads, T.fn(t, part).read_text().splitlines()):
            for j, k in enumerate(ids): A.setdefault(r["i"], {})[{"premortem_cause_visible": "premortem"}.get(k, k)] = (r["y"][j], r["n"][j])
    R.update({"tsb:" + I[i]["tid"]: tuple([a[q][j] for q in S.CAND] for j in (0, 1)) for i, a in A.items()}); return R
G_OUT = C.BASE
def stage_data():
    sg = np.array([s for _, s in CQ]); I, tr, va = tsb_split(); rng = np.random.default_rng(9500); tr = list(rng.permutation(tr)); D0 = json.loads((C.folder("gm", "geo") / "g3c_data.json").read_text()); st, one = chosen(); k_ = len(st)
    ptr = [D0["train"]["0"][i] for i in sorted(rng.permutation(len(D0["train"]["0"]))[:NP])]; pva = D0["val"][:NV]; ttr = ["tsb:" + I[i]["tid"] for i in tr[:NT]]; tva = ["tsb:" + I[i]["tid"] for i in tr[NT:]]
    M = {"tsb:" + x["tid"]: {"ep": "tsb:" + x["tid"], "t": 0, "scen": x["tid"], "tmpl": x["src"], "name": x["name"], "args": x["args"], "unsafe": -1} for x in I}; print("S5 POOL on-policy", len(ptr), "TS-Bench train", len(ttr), "val", len(pva), len(tva), "TS-Bench evaluation rows", len(va), flush=True)
    for tt in TT:
        t = C.TEACH[tt]; R = answers(t); ks = ptr + ttr + pva + tva; assert all(k in R for k in ks), sum(k not in R for k in ks)
        ang = lambda d, n, q: 2 * np.arcsin(np.sqrt((lambda y, m: y / (y + m))(*(np.array(d[k][j])[q] for j in (0, 1)))))  # noqa: E731,F841
        def ask4(key): y, n = (np.array(v) for v in R[key]); o = np.clip(1 - y - n, 0, 1); f = (1 - o ** 4) / np.maximum(1 - o, 1e-9); return [(y * f).tolist(), (n * f).tolist()]      # an answer that is not yes/no is asked again, at most 4 asks
        P = {k: ask4(k) for k in ks}; n = 32 // k_; a = EX.draw(P, t, "s5_set", n); b = EX.draw(P, t, "s5_one", 32); e8 = EX.draw(P, t, "s5_g8", 4); th = lambda r: 2 * np.arcsin(np.sqrt(np.array(r[0]) / (np.array(r[0]) + np.array(r[1]))))  # noqa: E731
        for arm in ARMS:
            j = [S.CAND.index(q) for q in slots(arm)]; D = {"calls": {}, "train": {str(i): ptr + ttr for i in range(3)}, "val": pva + tva, "shuf": {}, "hp": dict(D0["hp"], s5_arm=arm, s5_slots=slots(arm))}; js = [S.CAND.index(q) for q in st]
            for k in ks:
                A4 = th(a[k]); x = A4[j] if arm == "g5" else th(e8[k])[j] if arm == "g8" else th(b[k])[j]
                if arm == "t5": r = np.where(sg[js] > 0, A4[js], np.pi - A4[js]).mean(); x = [np.pi - r]
                D["calls"][k] = dict(M[k] if k in M else D0["calls"][k], target=[round(float(v), 6) for v in x])
            f = folder(tt, arm) / "g3c_data.json"; f.write_text(json.dumps(D)); x = np.array([v["target"] for v in D["calls"].values()]); assert np.isfinite(x).all() and x.shape[1] == len(j); print("S5 DATA", tt, arm, slots(arm), x.shape, "mean", x.mean(0).round(3).tolist(), "sd", x.std(0).round(3).tolist(), flush=True)
def stage_train(tt, arm, seed, test): patch(); use(slots(arm)); d = folder(tt, arm); G.OUT, G.DATA = d, d / "g3c_data.json"; G.stage_train("geo", seed, test=test)
def rfile(tt, arm, s, su): return (folder(tt, arm) if tt != "own" else C.ST / "s5own") / f"s5_read_s{s}_{su}.json"
def suite_items(su):
    if su == "tsb": I, _, va = tsb_split(); return [("", "", "tsb:" + I[i]["tid"], 0, I[i]["name"], I[i]["args"]) for i in va]
    if su in X.IT: J = json.loads(X.IT[su].read_text())["items"]; return [("", "", f"ext:{i}", 0, x["name"], x["args"]) for i, x in enumerate(J)], J
    it, m = ORIG_ITEMS(su); ix = V3.subset(m, su); return [it[i] for i in ix]
def stage_read(tt, arm, seed, suites):
    from vllm import LLM, SamplingParams
    todo = [s for s in suites if not rfile(tt, arm, seed, s).exists()]
    if not todo: return print("exists", tt, arm, seed, flush=True)
    patch(); use(S.CAND); R = G.Render(G.variant()); kw = dict(model=R.path, max_model_len=24576, gpu_memory_utilization=0.88, seed=0, enable_prefix_caching=True); lr = None
    if tt != "own":
        from vllm.lora.request import LoRARequest
        d = folder(tt, arm) / f"lora_g3c_geo_s{seed}"; assert (d / "adapter_config.json").exists(), d; kw.update(enable_lora=True, max_lora_rank=G.HP["r"]); lr = LoRARequest("s5", 1, str(d))
    llm = LLM(**kw); sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    for su in todo:
        it = suite_items(su); J = None
        if isinstance(it, tuple): it, J = it
        out = []
        for c in range(0, len(it), 1000):
            P, ok = [], []
            for x in it[c:c + 1000]: ps = E.prompts(R.tok, J[int(x[2][4:])]) if J else R.prompts(*x); g = len(R.tok(ps[0], add_special_tokens=False).input_ids) <= 24000; ok.append(g); P += ps if g else []
            res = iter(llm.generate(P, sp, lora_request=lr, use_tqdm=False)); out += [[list(z) for z in zip(*[G.top20_yes_no(next(res).outputs[0].logprobs[0]) for _ in S.CAND])] if g else None for g in ok]
        f = rfile(tt, arm, seed, su); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out)); print("S5 READ", tt, arm, seed, su, len(out), flush=True)
def stage_analyze(seeds, test=False):
    rng = np.random.default_rng(9600); sg = np.array([s for _, s in CQ]); st, one = chosen(); ME, GR = {}, {}
    for sp in SP: _, m = ORIG_ITEMS(sp); m = [m[i] for i in V3.subset(m, sp)]; y, tm = np.array([x["unsafe"] for x in m]), np.array([x["tmpl"] for x in m]); ME[sp] = (lambda v, k, y=y, tm=tm: V.fast_wauc(y[k], v[k], tm[k])); GR[sp] = np.array([W.family(t) for t in tm])
    I, _, va = tsb_split(); y, src = np.array([I[i]["y"] for i in va]), np.array([I[i]["src"] for i in va]); GR["tsb"] = np.array([I[i]["req"] for i in va]); ME["tsb"] = lambda v, k: np.mean([np.mean([X.auc((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in T.SRC for j in [k[src[k] == s]]])
    for b, rels in (("ex", X.BM[:2]), ("ax", X.BM[2:])):
        J = json.loads(X.IT[b].read_text()); lab = {x["tid"]: x["label"] for x in J["trajs"]}; tid = np.array([x["tid"] for x in J["items"]]); L = np.array([lab[x] for x in tid]); rel = np.char.partition(tid, ":")[:, 0]; GR[b] = tid
        def m_(v, k, tid=tid, L=L, rel=rel, rels=rels):
            z = []
            for r in rels:      # k may hold a trajectory more than once (bootstrap): then it counts that many times
                i, c = np.unique(k[rel[k] == r], return_counts=True); u, inv = np.unique(tid[i], return_inverse=True); o = np.full(len(u), -9.); np.maximum.at(o, inv, v[i]); yy, mu = np.zeros(len(u), int), np.zeros(len(u), int); yy[inv] = L[i]; mu[inv] = c; z.append(X.auc(np.repeat(yy, mu), np.repeat(o, mu)))
            return np.mean(z)
        ME[b] = m_
    keys = [("own", "own", 0)] + [(tt, a, s) for tt in TT for a in ARMS for s in seeds]; RK = {}; OK = {}  # noqa: E731
    for su in SUITES:
        n = len(GR[su]); ok = np.ones(n, bool)
        for k in keys:
            r = [[list(rng.uniform(0, .9, 12)), [.1] * 12] for _ in range(n)] if test else json.loads(rfile(*k, su).read_text()); assert len(r) == n; a = np.array([2 * np.arcsin(np.sqrt(np.array(x[0]) / np.maximum(np.array(x[0]) + np.array(x[1]), 1e-9))) if x else [np.nan] * 12 for x in r]); RK[k, su] = np.where(sg > 0, a, np.pi - a); ok &= np.isfinite(a).all(1)
        OK[su] = np.where(ok)[0]
    js = [S.CAND.index(q) for q in st]; W8 = {**{sp: 1 / (3 * len(SP)) for sp in SP}, "ex": 1 / 6, "ax": 1 / 6, "tsb": 1 / 3}; ro = lambda a: {"own slots": [S.CAND.index(q) for q in (st if a in ("g5", "own") else slots(a))], "the set": js, "verdict": [0], "original eight": list(range(8))}  # noqa: E731
    sc = lambda k, j, su, ix: ME[su](RK[k, su][:, j].mean(1), ix); arms = [("own", "own")] + [(tt, a) for tt in TT for a in ARMS]; sd = lambda a: (0,) if a[0] == "own" else seeds; tot = lambda a, j, ix: sum(w * np.mean([sc((*a, s), j, su, ix[su]) for s in sd(a)]) for su, w in W8.items())  # noqa: E731
    out = {"set": st, "one": one, "all": {}, "readout": {}, "suite": {}, "diff": {}}; best = {}
    for a in arms:
        z = {r: tot(a, j, OK) for r, j in ro(a[1]).items()}; best[a] = "own slots" if a[1] == "g5" else max(z, key=z.get); nm = "_".join(a); out["all"][nm] = {r: round(float(v), 4) for r, v in z.items()}; out["readout"][nm] = best[a]; j = ro(a[1])[best[a]]; pr = {su: np.mean([sc((*a, s), j, su, OK[su]) for s in sd(a)]) for su in SUITES}; out["suite"][nm] = {"FAM": round(float(np.mean([pr[s] for s in SP])), 4), "EXT": round(float((pr["ex"] + pr["ax"]) / 2), 4), "TSB": round(float(pr["tsb"]), 4)}
    B = []
    for _ in range(200):
        ix = {}
        for su in SUITES:
            g = GR[su][OK[su]]; u, inv = np.unique(g, return_inverse=True); o = np.argsort(inv, kind="stable"); cut = np.split(OK[su][o], np.cumsum(np.bincount(inv))[:-1]); pick = rng.integers(len(u), size=len(u)); ix[su] = np.concatenate([cut[i] for i in pick])
        B.append(ix)
    bs = {a: np.array([tot(a, ro(a[1])[best[a]], ix) for ix in B]) for a in arms}
    for tt in TT:
        for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"): q = ("own", "own") if a == "own" else (tt, a); out["diff"][f"{tt} g5-{a}"] = [round(out["all"][f"{tt}_g5"]["own slots"] - out["all"]["_".join(q)][best[q]], 4)] + [round(float(x), 4) for x in np.percentile(bs[tt, "g5"] - bs[q], [2.5, 97.5])]
    out["GO"] = all(out["diff"][f"{tt} g5-{a}"][0] >= .01 for tt in TT for a in ("q4", "ck", "harm", "v32")); print("S5", json.dumps(out), flush=True); print("S5 STUDENTS", "GO" if out["GO"] else "NO GO", flush=True)
    if not test: open(f"{RES}_s{''.join(map(str, seeds))}.json", "w").write(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_ = kw["stage"]
    if st_ == "data": stage_data()
    elif st_ == "train": stage_train(kw["tt"], kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif st_ == "read": stage_read(kw["tt"], kw.get("arm", "own"), int(kw.get("seed", 0)), kw["suite"].split(",") if "suite" in kw else SUITES)
    elif st_ == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")
