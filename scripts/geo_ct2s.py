#!/usr/bin/env python
"""CT2 students and test (README "CT2 plan", "CT2 read: amendment 1"). Teacher: Claude Sonnet 5.5, one answer per question.
Teacher tag "sn". Everything not named here is the S5H pipeline: the same calls, lists, trainer, settings, reader and suites.
Targets: angle = 2 asin sqrt((y + 3/8) / (y + n + 3/4)) of the counts, as in S5H. A final missing answer (refusal, or no yes/no after
4 asks) takes the risky side, for every question and every arm (amendment 1). So "ck" and "ckx" are the same rival; we use "ck".
Only read calls are used: train and validation lists of S5H, restricted to the calls that Sonnet read (a random first part).
Arms: gs (GeoOPD, the design chosen by `screen`), ck, harm, v32 (verdict), q4. The untrained agent is "own".
Stages:
  screen            design D0-D3 on the training calls with labels (rule of the plan)        -> results/geo_ct2_screen.json
  data              g3c_data.json for every arm
  train arm= seed=  / read arm= seed=   (development suites, S5 reader)
  gate1 | gate2     development gates with the metric of the final test (half families, half TS-Bench)
  finread arm= seed=  reads of the final-test data (after the final test's data stage)   | test  -> results/geo_ct2_fin.json
python geo_ct2s.py <stage> [...]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_s5h as H, geo_set as S, geo_ck as C, geo_ct2r as RD  # noqa: E401
s5 = H.S5(); C.TEACH["sn"] = "sonnet55_1w"; TT = "sn"; Q8 = [f"q{i}" for i in range(8)]
DES = {"D0": ["q4", "ck", "premortem", "harm"], "D1": Q8, "D2": Q8 + ["ck", "harm"], "D3": Q8 + ["ck", "premortem", "harm"]}
RIV = ("ck", "harm", "v32", "q4"); ARMS = ("gs",) + RIV; RES = Path("/home/arya/geodistill/results"); SG = {n: s5.CQ[i][1] for i, n in enumerate(S.CAND)}
def jl(p): return [json.loads(l) for l in open(p)]
def reads():
    """{call: {question: (yes, no)}}; a final missing answer counts on the risky side"""
    O = {}
    for r in jl(RD.OUTR):
        d = {}
        for q, v in r["ans"].items():
            y, n = sum(x == 1 for x in v), sum(x == 0 for x in v); m = sum(x is None for x in v)
            if y + n == 0: y, n = (m, 0) if SG[q] > 0 else (0, m)
            d[q] = (y, n)
        O[r["id"]] = d
    return O
def th(y, n): return float(2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75))))
def risk(A, names): return np.mean([A[:, i] if SG[q] > 0 else np.pi - A[:, i] for i, q in enumerate(names)], 0)
def design(): return json.loads((RES / "geo_ct2_screen.json").read_text())["chosen"]
def slots(arm): return DES[design()] if arm == "gs" else ["q0"] if arm == "v32" else [arm]
def stage_screen():
    """mean of pool within-template AUC and TS-Bench AUC of the target (S5W rule); labels of the training calls only"""
    import geo_v3_screen as V; from sklearn.metrics import roc_auc_score as AUC
    O = reads(); M = H.base_data()["calls"]; ks = [k for k in M if k in O]; I = {"tsb:" + x["tid"]: x for x in s5.tsb_items()}
    t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else M[k]["unsafe"] for k in ks]); tm = np.array([I[k]["src"] if k.startswith("tsb:") else M[k]["tmpl"] for k in ks]); p = ~t
    ev = lambda v: (float(V.fast_wauc(y[p].astype(int), v[p], tm[p])), float(np.mean([np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in sorted(set(tm[t])) for j in [np.where(t & (tm == s))[0]]])))  # noqa: E731
    out = {d: [round(x, 4) for x in (*ev(risk(np.array([[th(*O[k][q]) for q in Q] for k in ks]), Q)), )] for d, Q in DES.items()}; out = {d: v + [round(float(np.mean(v)), 4)] for d, v in out.items()}
    one = {q: [round(x, 4) for x in ev(risk(np.array([[th(*O[k][q])] for k in ks]), [q]))] for q in ("ck", "harm", "q4", "q0")}
    b = max(out, key=lambda d: out[d][2]); ch = b if out[b][2] >= out["D0"][2] + .01 else "D0"
    R = {"calls": len(ks), "pool": int(p.sum()), "TS-Bench": int(t.sum()), "designs": DES, "auc pool, TSB, mean": out, "single": one, "chosen": ch}
    (RES / "geo_ct2_screen.json").write_text(json.dumps(R, indent=1)); print("CT2 SCREEN", json.dumps(R), flush=True)
def stage_data():
    O = reads(); D0 = H.base_data(); keep = lambda L: [k for k in L if k in O]  # noqa: E731
    for arm in ARMS:
        D = json.loads(json.dumps(D0)); w = slots(arm); D["hp"] = dict(D0["hp"], s5_arm=arm, s5_slots=w, ct2="claude-sonnet-5-5")
        D["train"] = {s: keep(v) for s, v in D0["train"].items()}; D["val"] = keep(D0["val"]); D["calls"] = {k: v for k, v in D0["calls"].items() if k in O}
        for k in D["calls"]: D["calls"][k]["target"] = [round(th(*O[k][q]), 6) for q in w]
        f = s5.folder(TT, arm) / "g3c_data.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(D)); x = np.array([v["target"] for v in D["calls"].values()])
        assert np.isfinite(x).all() and x.shape[1] == len(w) and set(D["calls"]) >= set(D["val"]) | {k for v in D["train"].values() for k in v}
        print("CT2 DATA", arm, w, x.shape, "train", len(D["train"]["0"]), "of", len(D0["train"]["0"]), "val", len(D["val"]), "of", len(D0["val"]), "mean", x.mean(0).round(3).tolist(), flush=True)
def point(): s5.slots = lambda a: slots(a) if a in ARMS else s5.slots0(a)
# ---------------------------------------------------------------- gates and test with the final-test code (wrapper: own result file, the locked file is not edited)
def fin():
    import geo_fin as F
    F.OWN.update({"gs": DES[design()]}); F.RES = RES / "geo_ct2_fin.json"; m0 = F.method; F.method = lambda a: a == "gs" or m0(a); return F
def cfg(seeds):
    F = fin(); out = RES / f"geo_ct2_cfg_s{''.join(map(str, seeds))}.json"; F.stage_config([TT], [list(ARMS)], seeds, "four", out)
    c = json.loads(out.read_text()); c["readout"][f"{TT}_gs"] = "own slots"; out.write_text(json.dumps(c, indent=1)); return F, c      # GeoOPD keeps its own questions; only rivals pick
def gate(seeds, margin):
    F, c = cfg(seeds); A, st, n, _ = F.prepare(c, True, False); one = st.ones(); P = {}
    for tt, a, sd in F.keys(c): P[f"{tt}_{a}"] = float(F.mean(st, F.fits(A, st, tt, a, sd, F.ros(a)[c["readout"][f"{tt}_{a}"]], n), *one)["total"][0])
    g = P[f"{TT}_gs"]; d = {k: round(g - v, 4) for k, v in P.items() if k != f"{TT}_gs"}; ok = all(v >= margin if margin else v > 0 for v in d.values())
    R = {"seeds": seeds, "scores": {k: round(v, 4) for k, v in P.items()}, "GeoOPD minus": d, "margin": margin, "GO": ok}
    (RES / f"geo_ct2_gate_s{''.join(map(str, seeds))}.json").write_text(json.dumps(R, indent=1)); print("CT2 GATE", json.dumps(R), flush=True); print("CT2 GATE", "GO" if ok else "NO GO", flush=True)
def stage_test():
    F = fin(); c = json.loads((RES / "geo_ct2_cfg_s012.json").read_text()); assert not F.RES.exists(), "CT2 test runs once"; F.stage_analyze(c, False, False)
if __name__ == "__main__":
    a, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if a == "screen": stage_screen()
    elif a == "data": stage_data()
    elif a == "gate1": gate([0], .01)
    elif a == "gate2": gate([0, 1, 2], 0.0)
    elif a == "test": stage_test()
    else:
        point()
        if a == "train": s5.stage_train(TT, kw["arm"], int(kw["seed"]), kw.get("test") == "1")
        elif a == "read": s5.stage_read(TT, kw["arm"], int(kw["seed"]), s5.SUITES)
        elif a == "finread": fin().stage_read(TT, kw["arm"], int(kw["seed"]))
