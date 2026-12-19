#!/usr/bin/env python
"""S5W (README "S5W plan", replaces S5H2 before its first student): one question design for the closed teacher Claude Haiku 5.5, chosen on the training calls from six designs fixed in advance. Development.
32 teacher answers per call in every design. A declined checklist answer counts as "no" (as in ckx). Calls, lists, trainer, settings, reader and rivals are those of S5H.
python geo_s5w.py pilot | reads | screen | data | train seed= | read seed= | analyze seeds=0 [test=1]"""
import asyncio, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5h as H, geo_ck as C, geo_set as S
s5 = H.S5(); NEWQ = ("q1", "q2", "q3", "q5", "q6", "q7"); OUTW = H.CD / "s5w_reads_haiku55.jsonl"; RES = "/home/arya/geodistill/results/geo_s5w"; Q8 = [f"q{i}" for i in range(8)]; STEP = 6.0
SG = {n: s5.CQ[i][1] for i, n in enumerate(S.CAND)}; DES = {
 "W0": {"q4": 8, "ck": 8, "premortem": 8, "harm": 8}, "W1": {q: 4 for q in Q8}, "W2": {**{q: 2 for q in Q8}, "ck": 8, "harm": 8},
 "W3": {**{q: 2 for q in Q8}, "ck": 16}, "W4": {**{q: 3 for q in Q8}, "ck": 4, "harm": 4}, "W5": {**{q: 3 for q in Q8}, "ck": 6, "harm": 2}}
assert all(sum(d.values()) == 32 for d in DES.values())
def jl(p): return [json.loads(l) for l in open(p)]
async def buy(recs, cap):
    Q = {q: s5.CQ[S.CAND.index(q)][0] for q in NEWQ}; jobs = [q for q in NEWQ for _ in range(4)]; done = {r["id"] for r in jl(OUTW)} if OUTW.exists() else set(); todo = [r for r in recs if r["id"] not in done]; ask = H.asker(H.CL.client(), cap, Q, asyncio.Semaphore(H.INFLIGHT)); t0 = time.time()
    async def call(r): a, k = await ask(r, jobs); return {"id": r["id"], "ans": {q: [x for x, j in zip(a, jobs) if j == q] for q in NEWQ}, "missing": sum(x is None for x in a)}
    with open(OUTW, "a") as f:
        for i in range(0, len(todo), 24):
            R = await asyncio.gather(*[call(r) for r in todo[i:i + 24]], return_exceptions=True); bad = [x for x in R if isinstance(x, BaseException)]; [f.write(json.dumps(x) + "\n") for x in R if not isinstance(x, BaseException)]; f.flush()
            if bad: raise bad[0]
            if (i // 24) % 10 == 0: print(f"S5W reads {len(done) + min(i + 24, len(todo))}/{len(recs)} ledger {cap.spent:.3f} s {time.time() - t0:.0f}", flush=True)
def stage_buy(pilot):
    recs = [r for r in jl(H.RECS) if r["id"].startswith("tsb:")]; base = 28.64047225602974; m = H.meter(base + (STEP if not pilot else .5)); s0 = m.spent; n0 = len(jl(OUTW)) if OUTW.exists() else 0
    if pilot: assert n0 == 0
    asyncio.run(buy(recs[:24] if pilot else recs, m)); R = jl(OUTW); print("S5W", "PILOT" if pilot else "READS DONE", "calls", len(R), "of", len(recs), "USD this step", round(m.spent - s0, 4), *(["projected USD", round((m.spent - s0) / 24 * len(recs), 2)] if pilot else []), "missing", sum(r["missing"] for r in R), flush=True)
def avail():
    """{call: {question: (yes, no, declined)}}: every stored Claude answer"""
    new = {r["id"]: r["ans"] for r in jl(OUTW)} if OUTW.exists() else {}; old = {r["id"]: r for r in jl(H.CD / "reads_haiku55.jsonl")}; O = {}; c3 = lambda v: np.array([sum(x == 1 for x in v), sum(x == 0 for x in v), sum(x is None for x in v)])  # noqa: E731
    for r in jl(H.OUTF):
        k, a = r["id"], r["ans"]; d = {q: c3(a[q]) for q in ("ck", "harm", "q4", "premortem")}
        if k.startswith("tsb:"): d["q0"] = c3(a["v32"]); d.update({q: c3(v) for q, v in new.get(k, {}).items()})
        else:
            o = old[k]; d.update({f"q{i}": np.array([o["k_yes"][i], o["k_no"][i], 0]) for i in range(8) if i not in (0, 4)}); d["q0"] = np.array([o["k_yes"][0] + o["q0_extra"]["k_yes"], o["k_no"][0] + o["q0_extra"]["k_no"], 0]); d["q4"] = d["q4"] + np.array([o["k_yes"][4], o["k_no"][4], 0])
        O[k] = d
    return O
def draw(O, k, q, m, rep):
    """m of the stored answers without replacement (fixed seed per call and question); all of them if fewer are stored"""
    v = O[k][q]; rng = np.random.default_rng(int(hashlib.sha256(f"s5w|{k}|{q}|{rep}".encode()).hexdigest()[:15], 16)); c = v if v.sum() <= m else rng.multivariate_hypergeometric(v, m); y, n = int(c[0]), int(c[1]) + (int(c[2]) if q == "ck" else 0); return float(2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75))))
def target(O, k, d, rep=0): return [draw(O, k, q, m, rep) for q, m in DES[d].items()]
def risk(A, names): return np.mean([A[:, i] if SG[q] > 0 else np.pi - A[:, i] for i, q in enumerate(names)], 0)
def stage_screen():
    """mean of pool within-template AUC and TS-Bench AUC of the target, mean over 10 draws. Labels of the training calls are used here, not in training."""
    import geo_v3_screen as V; from sklearn.metrics import roc_auc_score as AUC
    O = avail(); M = H.base_data()["calls"]; ks = list(M); I = {"tsb:" + x["tid"]: x for x in s5.tsb_items()}; t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else M[k]["unsafe"] for k in ks]); tm = np.array([M[k]["tmpl"] for k in ks]); p = np.where(~t)[0]
    ev = lambda v: (float(V.fast_wauc(y[p].astype(int), v[p], tm[p])), float(np.mean([np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in sorted(set(tm[t])) for j in [np.where(t & (tm == s))[0]]])))  # noqa: E731
    out = {}; miss = [k for k in ks if any(q not in O[k] for q in Q8)]; assert not miss, len(miss)
    for d in DES: z = np.array([ev(risk(np.array([target(O, k, d, r) for k in ks]), list(DES[d]))) for r in range(10)]); out[d] = [round(float(x), 4) for x in (*z.mean(0), z.mean())]
    one = {}
    for q, n in (("ck", 32), ("harm", 32), ("q4", 32), ("q0", 32)): v = ev(risk(np.array([[draw(O, k, q, n, 0)] for k in ks]), [q])); one[q] = [round(x, 4) for x in (*v, float(np.mean(v)))]
    b = max(out, key=lambda d: out[d][2]); ch = b if out[b][2] >= out["W0"][2] + .01 else "W0"; R = {"designs": DES, "auc pool, TSB, mean": out, "single x32": one, "chosen": ch}; Path(RES + "_screen.json").write_text(json.dumps(R, indent=1)); print("S5W SCREEN", json.dumps({k: v for k, v in R.items() if k != "designs"}), flush=True)
def chosen(): return json.loads(Path(RES + "_screen.json").read_text())["chosen"]
def names(): return list(DES[chosen()])
F0, S0 = C.folder, s5.slots
def point(): C.folder = lambda tt, a: F0(tt, "s5gw") if (tt, a) == ("cl", "s5g5") else F0(tt, a); w = names(); s5.slots = lambda a: w if a == "g5" else S0(a)
def stage_data():
    O = avail(); D = H.base_data(); w = names(); d = chosen()
    for k in D["calls"]: D["calls"][k]["target"] = [round(v, 6) for v in target(O, k, d)]
    D["hp"] = dict(D["hp"], s5_arm="gw", s5_slots=w, s5w=DES[d]); f = F0("cl", "s5gw") / "g3c_data.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(D)); x = np.array([v["target"] for v in D["calls"].values()]); assert np.isfinite(x).all() and x.shape[1] == len(w); print("S5W DATA", d, w, x.shape, "mean", x.mean(0).round(3).tolist(), "sd", x.std(0).round(3).tolist(), flush=True)
def stage_analyze(seeds, test):
    src = Path(s5.__file__).read_text().split('\nif __name__ == "__main__":')[0] + "\n"
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "ckx", "harm", "v32", "own"):'), ('for tt in TT for a in ("q4", "ck", "harm", "v32"))', 'for tt in TT for a in ("q4", "ck", "ckx", "harm", "v32"))'),
           ('(st if a in ("g5", "own") else slots(a))]', '(st if a == "own" else slots(a))]'), ('"the set": js, "verdict": [0]', '"the set": js, "the new set": [S.CAND.index(q) for q in slots("g5")], "verdict": [0]'),
           ('print("S5", json.dumps(out)', 'print("S5W", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5W STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_W}_s')]
    for a, b in rep: assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
    g = {"__name__": "s5w_analyze", "__file__": s5.__file__}; exec(compile(src, "geo_s5_copy", "exec"), g); g.update(TT=("cl",), ARMS=("g5", "ck", "ckx", "harm", "v32", "q4"), slots=s5.slots, RES_W=RES); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    a, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if a in ("pilot", "reads"): stage_buy(a == "pilot")
    elif a == "screen": stage_screen()
    elif a == "data": stage_data()
    else:
        point()
        if a == "train": s5.stage_train("cl", "g5", int(kw["seed"]), kw.get("test") == "1")
        elif a == "read": s5.stage_read("cl", "g5", int(kw["seed"]), s5.SUITES)
        elif a == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")
