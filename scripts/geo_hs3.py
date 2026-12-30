#!/usr/bin/env python
"""HS3 (README "HS3 plan"), step A: training settings for the few-labels setting (8B student, equal teacher time). geo_hs.py and geo_wp.py run unchanged below this file; only learning rate and number of epochs change.
SeqKD: 350 + 40 calls, lr 1e-4 or 3e-4, 2, 4 or 8 epochs. GeoOPD: 1,925 + 220 calls (Gemma-4) or 1,050 + 120 (Qwen3.8), lr 1e-4 or 3e-4, 2 or 4 epochs. Cosine schedule over all epochs; the epoch with the lowest own validation loss is kept. lr 1e-4 with 2 epochs is the student of the HS plan.
N= V= [LR= EP=] python geo_hs3.py train tt=gm|qw arm=ga|fs | read tt= arm= | readvr tt= arm=fs | check ; python geo_hs3.py score | dry (published students only, writes nothing)"""
import json, os, sys  # noqa: E401
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_hs as H  # noqa: E402
P, S5, B, N = H.P, H.S5, H.B, H.N; LR, EP = os.environ.get("LR", "1e-4"), int(os.environ.get("EP", 2)); M = .015; EQ = {"gm": 1925, "qw": 1050}; VA = {350: 40, 1925: 220, 1050: 120}
GRID = {"ga": [(l, e) for e in (2, 4) for l in ("1e-4", "3e-4")], "fs": [(l, e) for e in (2, 4, 8) for l in ("1e-4", "3e-4")]}; GRID["fsvr"] = GRID["fs"]; assert not H.SZ
tag = lambda lr, ep: "" if (lr, ep) == ("1e-4", 2) else f"lr{lr[0]}e{ep}"  # noqa: E731
size = lambda t, a: EQ[t] if a == "ga" else 350  # noqa: E731
H.SUF = f"n{N}" + tag(LR, EP); _e = H._e
def run_epochs(L, tr, va, loss, lr, ep, name, d, seed, **k):
    assert (lr, ep) == (1e-4, 2) and str(d).endswith(H.SUF) and (len(tr), len(va)) == (N, VA[N]), (lr, ep, str(d), len(tr), len(va)); print("HS3 SETTING lr", LR, "epochs", EP, "calls", len(tr), len(va), flush=True); return _e(L, tr, va, loss, float(LR), EP, name, d, seed, **k)
H._e = run_epochs
def score(dry):
    """development rows, seed 0, metric of the final test. For each teacher: the best of the 4 GeoOPD students against the best of the 12 text students (6 settings, one word or writes first), each at its best read-out; also GeoOPD with its first setting (not tuned) against the same text student"""
    import geo_fin as F
    f0 = H._f; lab = {}
    for t in EQ:
        for a, g in GRID.items():
            for lr, ep in g[:1] if dry else g: lab[t, f"{a} {lr} {ep}"] = (a, f"n{size(t, a)}" + tag(lr, ep))
    F.OWN.update({l: F.SET for _, l in lab}); S5.folder = lambda tt, arm: f0(tt, "".join(lab[tt, arm])) if (tt, arm) in lab else f0(tt, arm); R = {"score": {}, "best": {}, "lead": {}}
    for t in EQ:
        arms = [l for x, l in lab if x == t]; A, st, n, ok = F.prepare({"teachers": {t: arms}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); Z, W = {}, {}
        for a in [*arms, "own"]:
            tt, rr = ("own", {"own slots": F.SET, **F.ros("own")}) if a == "own" else (t, F.ros(a)); z = {r: F.fits(A, st, tt, a, [0], q, n) for r, q in rr.items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); Z[a], W[a] = z[b], s[b]
            R["score"][f"{t} {a}"] = {"read-out": b, **{str(k): round(float(v[0]), 4) for k, v in s[b].items()}}; print("HS3", t, a, R["score"][f"{t} {a}"], flush=True)
        best = lambda c: max((a for a in arms if a.split()[0] in c), key=lambda a: W[a]["total"][0]); g, x, g0 = best(("ga",)), best(("fs", "fsvr")), "ga 1e-4 2"; tot = lambda a: float(W[a]["total"][0])  # noqa: E731,B023
        for me in dict.fromkeys((g, g0)):
            bg = F.mean(st, Z[me], *D)
            for a in dict.fromkeys((x, best(("fs",)), best(("fsvr",)), "own")):
                ba = F.mean(st, Z[a], *D); q = {}
                for k in ("total", "FE", "TSB"): d = float(W[me][k][0] - W[a][k][0]); lo, hi = np.percentile(bg[k] - ba[k], [2.5, 97.5]); q[k] = [round(d, 4), round(float(min(lo, 2 * d - hi)), 4), round(float(max(hi, 2 * d - lo)), 4)]
                R["lead"][f"{t} {me} - {a}"] = q; print("HS3 LEAD", t, me, "-", a, q, flush=True)
        R["best"][t] = {"GeoOPD": g, "text": x, "lead": tot(g) - tot(x), "lead of GeoOPD without tuning": tot(g0) - tot(x)}
    R["GO"] = bool(all(v["lead"] >= M for v in R["best"].values())); print("HS3", R["best"], "(dry run, no decision)" if dry else "GO" if R["GO"] else "NO GO", flush=True)
    if not dry: o = Path("/home/arya/geodistill/results/geo_hs3_tune_dev.json"); assert not o.exists(); o.write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ in ("score", "dry"): score(s_ == "dry"); raise SystemExit
    if s_ != "check": assert N == size(kw["tt"], kw["arm"]) and H.V == VA[N] and (LR, EP) in GRID[kw["arm"]] and tag(LR, EP), (N, H.V, LR, EP, kw)
    if s_ == "train": P.train(kw["tt"], kw["arm"], 0, False)
    elif s_ == "read": S5.stage_read(kw["tt"], kw["arm"], 0, S5.SUITES)
    elif s_ == "readvr": assert kw["arm"] == "fs"; P.Q.stage_readvr(kw["tt"], "fs")
    elif s_ == "check": S5.patch(); R = H.G.Render(H.G.variant()); print("HS3 CHECK", R.path, [S5.folder(t, a).name for t in ("gm", "qw") for a in ("ga", "fs", "fsvr", "g5")], "lr", float(LR), "epochs", EP, "calls", N, H.V)
    else: raise SystemExit("unknown stage")
