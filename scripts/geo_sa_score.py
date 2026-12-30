#!/usr/bin/env python
"""SA (README "SA plan", change 1): the scorer. 0.6B students, 3e-4, 2 epochs, three seeds, five teachers. Rows, metric, draws and interval of MT (geo_fin2.py, geo_ft.py); every student at its best read-out on the development rows.
me = GeoOPD (Claude Haiku: arm hg, ten questions). Rivals: SeqKD one word, SeqKD writes first, single question (the verdict or the harm list, the one with the better teacher answers on the training calls: results/geo_sa_signal.json for the new teachers), the untrained 0.6B agent.
step1 : development rows; writes the read-outs (config) and the result once. GO if GeoOPD minus each of the two text read-outs, mean of the five teachers, is at least .010.
test  : the FIN2 data, once, after GO. PASS if (1) all four mean differences have a 95% interval above 0, (2) the mean of the two NEW teachers is above 0 for both text read-outs, (3) no single difference is below -.020.
dry   : checks without a decision: the seed-0 students of HS2 give the published numbers; random reads run through the whole code; a rival equal to GeoOPD gives 0 and no PASS.
python geo_sa_score.py step1 | test | dry"""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ.update(SZ="06", LR="3e-4", EP="2"); sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_hs2 as X, geo_ft as T  # noqa: E401,E402
F, S5, H = T.F, X.S5, X.H; assert F.S5 is S5; R0 = Path("/home/arya/geodistill/results"); CFG, DEV, SIG = R0 / "geo_sa_config.json", R0 / "geo_sa_dev.json", R0 / "geo_sa_signal.json"; RES = R0 / "geo_sa.json"
TT = ("gm", "qw", "go", "mu", "cl"); NEW = ("go", "mu"); S5.C.TEACH = dict(S5.C.TEACH, go="goss120_1w", mu="muse_1w"); assert S5.C.TEACH["cl"] == "claude_haiku55"; F.OWN.update(ga=F.SET, fs=F.SET, fsvr=F.SET, hg=F.W2, vw=["q0"], hw=["harm"])
_f = S5.folder; S5.folder = lambda tt, arm: _f(tt, arm + H.SUF) if arm in ("vw", "hw", "hg") else _f(tt, arm)
K = ("total", "FE", "TSB"); RIV = ("SeqKD, one word", "SeqKD, writes first", "single question", "untrained"); STOP, WORST = .010, -.020
def arms(t, sig): one = {"gm": "vw", "qw": "hw", "cl": "vw"}.get(t) or ("vw" if sig[t]["single v32"][2] >= sig[t]["single harm"][2] else "hw"); return ["hg" if t == "cl" else "ga", "fs", "fsvr", one]
def ci(x, b): return [round(float(x), 4)] + [round(float(v), 4) for v in T.both(x, b)]
def run(c, dev, fake=False, same=False):
    """c = teachers {t: [me, one word, writes first, single question]}, seeds, readout (empty: choose the best on the development rows)"""
    A, st, n, ok = F.prepare(c, dev, fake); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); R = {"rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "read-out": {}, "score": {}, "each seed": {}, "each teacher": {}, "mean": {}, "mean of the new teachers": {}}; V = {t: {} for t in c["teachers"]}; assert dev or c["readout"]
    if same: A.update({(t, a[1], s, u): A[t, a[0], s, u] for t, a in c["teachers"].items() for s in c["seeds"] for u in n})
    def go(t, a, sd):
        nm = f"{t}_{a}"; ro = F.ros(a); b = "own slots" if a == "own" else c["readout"].get(nm)
        if b is None: z = {r: float(F.mean(st, F.fits(A, st, t, a, sd, q, n), *one)["total"][0]) for r, q in ro.items()}; b = max(z, key=z.get)
        f = F.fits(A, st, t, a, sd, ro[b], n); p = F.mean(st, f, *one); R["read-out"][nm] = b; R["score"][nm] = {k: round(float(v[0]), 4) for k, v in p.items()}; R["each seed"][nm] = [round(float(st.ev(z, *one)["total"][0]), 4) for z in f]; print("SA", nm, b, R["score"][nm], R["each seed"][nm], flush=True); return p, F.mean(st, f, *D)
    own = go("own", "own", (0,))
    for t, a in c["teachers"].items(): V[t] = dict(zip(("me", *RIV), [go(t, x, c["seeds"]) for x in a])); V[t]["untrained"] = own
    m = lambda r, tt: {k: ci(np.mean([V[t]["me"][0][k][0] - V[t][r][0][k][0] for t in tt]), np.mean([V[t]["me"][1][k] - V[t][r][1][k] for t in tt], 0)) for k in K}  # noqa: E731
    for r in RIV:
        if not all(r in v for v in V.values()): continue
        for t in V: R["each teacher"][f"{t} - {r}"] = m(r, (t,))
        R["mean"][r] = m(r, tuple(V)); w = tuple(t for t in V if t in NEW)
        if w: R["mean of the new teachers"][r] = m(r, w)
    for g in ("each teacher", "mean", "mean of the new teachers"): [print("SA", g, k, v["total"], "families", v["FE"][0], "public part", v["TSB"][0], flush=True) for k, v in R[g].items()]
    return R
def decide(R): a = all(R["mean"][r]["total"][1] > 0 for r in RIV); b = all(R["mean of the new teachers"][r]["total"][0] > 0 for r in RIV[:2]); c = all(v["total"][0] >= WORST for v in R["each teacher"].values()); return {"1 all four means above 0": bool(a), "2 new teachers above both text read-outs": bool(b), "3 no difference below -.020": bool(c), "PASS": bool(a and b and c)}
def stop(R): return bool(all(R["mean"][r]["total"][0] >= STOP for r in RIV[:2]))
if __name__ == "__main__":
    s_ = sys.argv[1]
    if s_ == "step1":
        assert not DEV.exists() and not CFG.exists(), "it runs once"; g = json.loads(SIG.read_text()); c = {"teachers": {t: arms(t, g) for t in TT}, "seeds": [0, 1, 2], "readout": {}}; R = run(c, True); R["GO"] = stop(R); c["readout"] = R["read-out"]; c["development GO"] = R["GO"]
        CFG.write_text(json.dumps(c, indent=1)); DEV.write_text(json.dumps(R, indent=1)); print("SA STEP 1", "GO" if R["GO"] else "STOP, no test", flush=True)
    elif s_ == "test":
        c = json.loads(CFG.read_text()); assert c["development GO"] and not RES.exists(), "no GO, or it ran already"; assert all(f.exists() for f in T.FIRST), "the FIN2 analyses run first"
        R = run(c, False); R["decision"] = decide(R); RES.write_text(json.dumps(R, indent=1)); print("SA TEST", R["decision"], flush=True)
    elif s_ == "dry":
        F.NB = 200; P = json.loads((R0 / "geo_hs2_tune06_dev.json").read_text())["score"]; R = run({"teachers": {t: ["ga", "fs", "fsvr"] for t in ("gm", "qw")}, "seeds": [0], "readout": {}}, True)
        for t in ("gm", "qw"):
            for a in ("ga", "fs", "fsvr"): p = P[f"{t} {a} 3e-4 2"]; assert abs(p["total"] - R["score"][f"{t}_{a}"]["total"]) < 2e-4, (t, a, p, R["score"][f"{t}_{a}"])
        print("SA DRY 1 ok: the published HS2 scores come back; no decision", flush=True); c = {"teachers": {t: arms(t, {x: {"single v32": [0, 0, 1], "single harm": [0, 0, 0]} for x in NEW}) for t in TT}, "seeds": [0, 1, 2], "readout": {}}
        R = run(dict(c, readout={f"{t}_{a}": "own slots" for t, b in c["teachers"].items() for a in b}), True, True); assert not decide(R)["PASS"]; print("SA DRY 2 ok: random reads", decide(R), "step 1", stop(R), flush=True)
        R = run(dict(c, readout={f"{t}_{a}": "the set" if a in ("fs", "ga", "hg") else "own slots" for t, b in c["teachers"].items() for a in b}), True, True, True); assert all(R["each teacher"][f"{t} - {RIV[0]}"]["total"] == [0, 0, 0] for t in TT) and not decide(R)["PASS"] and not stop(R); print("SA DRY 3 ok: an equal rival gives 0", flush=True)
    else: raise SystemExit("unknown stage")
