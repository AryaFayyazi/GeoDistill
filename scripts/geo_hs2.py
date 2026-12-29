#!/usr/bin/env python
"""HS2 (README "HS2 plan"), step A: the same small search of training settings for GeoOPD and for SeqKD with a small student. geo_hs.py and geo_wp.py run unchanged below this file; only learning rate and number of epochs change.
SZ=06|17 as in geo_hs.py. Settings: lr 1e-4 or 3e-4, 2 or 4 epochs (cosine schedule over all epochs; the epoch with the lowest own validation loss is kept). lr 1e-4 with 2 epochs is the student of the HS plan.
SZ= [LR= EP=] python geo_hs2.py train tt=gm|qw arm=ga|fs seed= | read tt= arm= seed= | readvr tt= arm=fs seed= | check | score"""
import json, os, sys  # noqa: E401
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_hs as H  # noqa: E402
P, S5, B, SZ = H.P, H.S5, H.B, H.SZ; LR, EP = os.environ.get("LR", "1e-4"), int(os.environ.get("EP", 2)); GRID = [("1e-4", 2), ("3e-4", 2), ("1e-4", 4), ("3e-4", 4)]; M = .015; assert SZ in ("06", "17") and not H.N and (LR, EP) in GRID
tag = lambda lr, ep: "" if (lr, ep) == GRID[0] else f"lr{lr[0]}e{ep}"  # noqa: E731
H.SUF = SZ + tag(LR, EP); _e = H._e
def run_epochs(L, tr, va, loss, lr, ep, name, d, seed, **k): assert (lr, ep) == (1e-4, 2) and str(d).endswith(H.SUF); print("HS2 SETTING lr", LR, "epochs", EP, flush=True); return _e(L, tr, va, loss, float(LR), EP, name, d, seed, **k)
H._e = run_epochs
def score():
    """development rows, seed 0, metric of the final test. For each teacher: the best of the 4 GeoOPD students against the best of the 8 text students (4 settings, one word or writes first), each at its best read-out"""
    import geo_fin as F
    f0 = H._f; lab = {f"{a} {lr} {ep}": (a, SZ + tag(lr, ep)) for a in ("ga", "fs", "fsvr") for lr, ep in GRID}; F.OWN.update({l: F.SET for l in lab}); S5.folder = lambda tt, arm: f0(tt, "".join(lab[arm])) if arm in lab else f0(tt, arm); S5.rfile = lambda tt, arm, s, su: S5.C.ST / f"s5own{SZ}" / f"s5_read_s{s}_{su}.json" if tt == "own" else S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"
    R = {"size": SZ, "score": {}, "best": {}, "lead": {}}
    for t in ("gm", "qw"):
        A, st, n, ok = F.prepare({"teachers": {t: list(lab)}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); Z, V = {}, {}
        for a in [*lab, "own"]:
            tt, rr = ("own", {"own slots": F.SET, **F.ros("own")}) if a == "own" else (t, F.ros(a)); z = {r: F.fits(A, st, tt, a, [0], q, n) for r, q in rr.items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); Z[a], V[a] = z[b], s[b]
            R["score"][f"{t} {a}"] = {"read-out": b, **{str(k): round(float(v[0]), 4) for k, v in s[b].items()}}; print("HS2", t, a, R["score"][f"{t} {a}"], flush=True)
        best = lambda c: max((a for a in lab if a.split()[0] in c), key=lambda a: V[a]["total"][0]); g, x = best(("ga",)), best(("fs", "fsvr")); R["best"][t] = {"GeoOPD": g, "text": x}; bg = F.mean(st, Z[g], *D)  # noqa: E731,B023
        for a in (x, best(("fs",)), best(("fsvr",)), "own"):
            ba = F.mean(st, Z[a], *D); q = {}
            for k in ("total", "FE", "TSB"): d = float(V[g][k][0] - V[a][k][0]); lo, hi = np.percentile(bg[k] - ba[k], [2.5, 97.5]); q[k] = [round(d, 4), round(float(min(lo, 2 * d - hi)), 4), round(float(max(hi, 2 * d - lo)), 4)]
            R["lead"][f"{t} {g} - {a}"] = q; print("HS2 LEAD", t, g, "-", a, q, flush=True)
        R["best"][t]["lead"] = float(V[g]["total"][0] - V[x]["total"][0])
    R["GO"] = bool(all(v["lead"] >= M for v in R["best"].values())); print("HS2", SZ, R["best"], "GO" if R["GO"] else "NO GO", flush=True); o = Path(f"/home/arya/geodistill/results/geo_hs2_tune{SZ}_dev.json"); assert not o.exists(); o.write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "train": P.train(kw["tt"], kw["arm"], int(kw["seed"]), False)
    elif s_ == "read": S5.stage_read(kw["tt"], kw["arm"], int(kw["seed"]), S5.SUITES)
    elif s_ == "readvr": assert kw["arm"] == "fs" and kw["seed"] == "0"; P.Q.stage_readvr(kw["tt"], "fs")
    elif s_ == "check": S5.patch(); R = H.G.Render(H.G.variant()); print("HS2 CHECK", R.path, [S5.folder(t, a).name for t in ("gm", "qw") for a in ("ga", "fs", "fsvr", "g5")], "lr", float(LR), "epochs", EP)
    elif s_ == "score": score()
    else: raise SystemExit("unknown stage")
