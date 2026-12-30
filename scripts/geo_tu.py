#!/usr/bin/env python
"""TU (README "TU plan"): does the comparison of the final test depend on the training setting? The students of the WP and WP2 plans (8B, 3,500 calls) with learning rate 3e-4 in place of 1e-4, the same for every method. geo_wp.py and geo_wp2.py run unchanged below this file.
ga = GeoOPD, fs = SeqKD (one word), fsvr = the same student, writes first, vw / hw = single question (verdict for Gemma-4, harm list for Qwen3.8). Students get their own folders (s5galr3e2 and so on).
python geo_tu.py check | train tt=gm|qw arm=ga|fs|vw|hw seed= | read tt= arm= seed= | readvr tt= arm=fs seed= | score | dry (published students only, writes nothing)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp2 as W2  # noqa: E402
W, S5, B, G, SET = W2.W, W2.S5, W2.B, W2.G, W2.W.SET; LR, SUF = 3e-4, "lr3e2"; ONE = {"gm": "vw", "qw": "hw"}; NEW = ("ga", "fs", "fsvr", "vw", "hw"); R0 = Path("/home/arya/geodistill/results")
_f, _e = S5.folder, B.run_epochs
def on():
    """send new students to their own folders and change the learning rate; not used by score"""
    S5.folder = lambda tt, arm: _f(tt, arm + SUF) if arm in NEW else _f(tt, arm)
    S5.rfile = lambda tt, arm, s, su: S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"
    def run_epochs(L, tr, va, loss, lr, ep, name, d, seed, **k):
        assert (lr, ep) == (1e-4, 2) and str(d).endswith(SUF) and len(tr) > 3000, (lr, ep, str(d), len(tr)); print("TU SETTING lr", LR, "epochs", ep, "calls", len(tr), len(va), Path(d).name, flush=True); return _e(L, tr, va, loss, LR, ep, name, d, seed, **k)
    B.run_epochs = run_epochs
def score(dry):
    """development rows, seed 0, metric of the final test. For each teacher and each of the four (GeoOPD, SeqKD one word, SeqKD writes first, single question): the setting with the higher score at the best read-out. Then GeoOPD minus each rival, both at their chosen setting, for each teacher and as the mean of the two teachers"""
    import geo_fin as F
    r0 = S5.rfile; sets = [""] if dry else ["", SUF]; lab = {(a + (" 3e-4" if s else " 1e-4")): (a, s) for a in NEW for s in sets}; F.OWN.update({l: SET if a in ("ga", "fs", "fsvr") else {"vw": ["q0"], "hw": ["harm"]}[a] for l, (a, _) in lab.items()})
    S5.folder = lambda tt, arm: _f(tt, "".join(lab[arm])) if arm in lab else _f(tt, arm); S5.rfile = lambda tt, arm, s, su: r0(tt, arm, s, su) if tt == "own" else S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"
    R = {"score": {}, "choice": {}, "each teacher": {}, "mean of the teachers": {}}; V = {}; K = ("total", "FE", "TSB"); RIV = {"SeqKD, one word": "fs", "SeqKD, writes first": "fsvr", "single question": None, "untrained": "own"}
    for t in ONE:
        arms = [l for l, (a, _) in lab.items() if a not in ONE.values() or a == ONE[t]]; A, st, n, ok = F.prepare({"teachers": {t: arms}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); Z, Y = {}, {}
        for a in [*arms, "own"]:
            tt, rr = ("own", {"own slots": F.SET, **F.ros("own")}) if a == "own" else (t, F.ros(a)); z = {r: F.fits(A, st, tt, a, [0], q, n) for r, q in rr.items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); Z[a], Y[a] = z[b], s[b]
            R["score"][f"{t} {a}"] = {"read-out": b, **{str(k): round(float(v[0]), 4) for k, v in s[b].items()}}; print("TU", t, a, R["score"][f"{t} {a}"], flush=True)
        pick = lambda m: "own" if m == "own" else max((a for a in arms if lab[a][0] == m), key=lambda a: float(Y[a]["total"][0]))  # noqa: E731,B023
        for m in ("ga", *RIV): x = pick("ga" if m == "ga" else RIV[m] or ONE[t]); R["choice"][f"{t} {m}"] = x; V[t, m] = (Y[x], F.mean(st, Z[x], *D))
    def ci(x, b): l, h = np.percentile(b, [2.5, 97.5]); return [round(x, 4), round(float(min(l, 2 * x - h)), 4), round(float(max(h, 2 * x - l)), 4)]
    for r in RIV:
        d = {t: {k: (float(V[t, "ga"][0][k][0] - V[t, r][0][k][0]), V[t, "ga"][1][k] - V[t, r][1][k]) for k in K} for t in ONE}
        for t in ONE: R["each teacher"][f"{t} - {r}"] = {k: ci(*d[t][k]) for k in K}
        R["mean of the teachers"][r] = {k: ci(float(np.mean([d[t][k][0] for t in ONE])), np.mean([d[t][k][1] for t in ONE], 0)) for k in K}
    R["changed"] = sorted(k for k, v in R["choice"].items() if v.endswith("3e-4"))
    for g in ("choice", "each teacher", "mean of the teachers"): [print("TU", g, k, v) for k, v in R[g].items()]
    print("TU", "(dry run)" if dry else "changed settings:", R["changed"], flush=True)
    if not dry: o = R0 / "geo_tu_dev.json"; assert not o.exists(); o.write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ in ("score", "dry"): score(s_ == "dry"); raise SystemExit
    on()
    if s_ == "check":
        W2.selftest(); [print("TU CHECK", t, [S5.folder(t, a).name for a in ("ga", "fs", "fsvr", ONE[t])], "data", S5.folder(t, "g5").name, W2.ONE[ONE[t]], "read", S5.rfile(t, "fsvr", 0, "tsb").name, "suites", S5.SUITES) for t in ONE]; raise SystemExit
    tt, arm, seed = kw["tt"], kw["arm"], int(kw["seed"]); assert arm in ("ga", "fs", ONE[tt])
    if s_ == "train": W2.train_one(tt, arm, seed) if arm in W2.ONE else W.train(tt, arm, seed, False)
    elif s_ == "read": S5.stage_read(tt, arm, seed, S5.SUITES)
    elif s_ == "readvr": assert arm == "fs"; W2.readvr(tt, seed)
    else: raise SystemExit("unknown stage")
