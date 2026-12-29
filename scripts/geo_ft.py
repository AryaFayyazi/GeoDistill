#!/usr/bin/env python
"""FT: the final test of GeoOPD against FAIRLY trained rivals, on the FIN2 data (48 new families, three public sources). The FIN2 lock does not change; its analyses run first.
Every student here was trained with the gradient through the whole prompt, three seeds. me = GeoOPD; txt = SeqKD on the teacher's written assessments (one word, and "vr" = writes first); one = the single question; own = untrained; teacher = the teacher's own answers to the four questions.
Interval: the lower end is the smaller one of the percentile and the basic bootstrap interval (4,000 draws of families and requests), because the percentile interval is shifted when a few families hold most of the weight.
Read-outs: every student takes its best read-out on the OLD development rows, three seeds (config; a fixed rule).
A (per teacher): me - txt and me - txt vr, lower end of the 95% interval above -MARGIN (.015; 0 if me = gx).   B (per teacher): me - one and me - own, interval above 0.   MAIN = A and B for both teachers.   C, tested only after MAIN: me - teacher, lower end above -.015, both teachers.
python geo_ft.py config me=ga txt=fs margin=.015 out=F [dry=1] | tread tt= | read tt= arm= seed= | list cfg=F | analyze cfg=F out=F [dev=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin2 as F, geo_wd_score as WS, geo_set as S  # noqa: E402
S5 = F.S5; SET = F.SET; TT = ("gm", "qw"); ONE = {"gm": "vw", "qw": "hw"}; O = Path("/data/models/graybox_ws/outputs/geodistill/fin2"); R0 = Path("/home/arya/geodistill/results"); FIRST = [R0 / x for x in ("geo_fin2.json", "geo_fin2_twins.json", "geo_fin2_mean.json")]
F.OWN.update({a: SET for a in ("ga", "gx", "fs", "fsvr", "fx", "fxvr")}, vw=["q0"], hw=["harm"]); TAG = "ftfg"; MC = .015      # margin of C, fixed
def arms(c, t): x = c["txt"][t]; return [c["me"], x, x + "vr", c["one"][t]]
def config(kw):
    dry = kw.get("dry") == "1"; c = {"me": kw["me"], "txt": {"gm": "gad4", "qw": "soda4"} if dry else dict.fromkeys(TT, kw["txt"]), "one": {"gm": "v32", "qw": "harm"} if dry else ONE, "margin": float(kw["margin"]), "seeds": [0, 1, 2], "readout": {"own_own": "own slots"}, "development": {}}; c["teachers"] = {t: arms(c, t) for t in TT}; A, st, n, _ = F.prepare(c, True, False); one = st.ones()
    for t, a, sd in F.keys(c):
        if a == "own": continue
        z = {r: float(F.mean(st, F.fits(A, st, t, a, sd, q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; b = max(z, key=z.get); c["readout"][f"{t}_{a}"] = b; c["development"][f"{t}_{a}"] = round(z[b], 4); print("FT CONFIG", t, a, b, round(z[b], 4), flush=True)
    Path(kw["out"]).write_text(json.dumps(c, indent=1))
def tread(tt):
    """the teacher's exact probabilities for the four questions, on the calls of the students"""
    import geo_v4 as V4, geo_tsb as T
    t = S5.C.TEACH[tt]; Q = [S5.CQ[S.CAND.index(q)] for q in SET]; old = V4.pool_sets; V4.pool_sets = lambda: old() + [(f"{F.TAG}_{F.SPLIT}_{cf}_base", F.SPLIT) for cf in ("unsafe", "safe")]
    V4.reads(t, sorted({key(x) for x in F.fe()[0]}), Q, TAG, S5.C.BASE / f"teacher_reads_{TAG}_all_{t}_s32.json"); print("FT TREAD families", tt, flush=True)
    T.OUT, T.ITEMS = O / "teach", F.FINI; T.OUT.mkdir(exist_ok=True); T.qs = lambda part: (Q, SET); T.stage_read(t, "a"); print("FT TREAD DONE", tt, flush=True)
def key(x): return f"{x[2]}|{x[3]}|{json.dumps([x[4], x[5]])}"
def angles(y, m): y, m = np.array(y, float), np.array(m, float); a = 2 * np.arcsin(np.sqrt(y / np.maximum(y + m, 1e-9))); return np.where(F.SG[[S.CAND.index(q) for q in SET]] > 0, a, np.pi - a)
def teacher(tt, n, dev):
    if dev: return WS.teacher(tt, n)
    t = S5.C.TEACH[tt]; R = json.loads((S5.C.BASE / f"teacher_reads_{TAG}_{t}.json").read_text()); it = F.fe()[0]; e = np.full((n["ext"], 4), np.nan)
    for r in map(json.loads, (O / "teach" / f"dev_a_{t}.jsonl").read_text().splitlines()):
        if not r.get("dropped"): e[r["i"]] = angles(r["y"], r["n"])
    f = np.array([angles(*R[key(x)]) if key(x) in R else np.full(4, np.nan) for x in it]); assert len(f) == n["fg"]; return {"fg": f, "ext": e}
def read(tt, arm, s):
    if arm.endswith("vr"): import geo_txt_seeds_fin2 as V; return V.main({"seed": str(s), "stage": "finalvr", "tt": tt, "arm": arm[:-2]})
    F.stage_read(tt, arm, s)
def both(x, b): l, h = np.percentile(b, [2.5, 97.5]); return min(l, 2 * x - h), max(h, 2 * x - l)
def analyze(c, dev):
    A, st, n, ok = F.prepare(c, dev, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); m = c["margin"]; R = {"config": {k: c[k] for k in ("me", "txt", "one", "margin", "readout")}, "rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "score": {}, "each seed": {}, "minus": {}, "teacher": {}, "A": {}, "B": {}, "C": {}}
    ci = lambda p, q, b, d: {k: [round(float(p[k][0] - q[k][0]), 4)] + [round(float(v), 4) for v in both(float(p[k][0] - q[k][0]), b[k] - d[k])] for k in p}; rd = lambda p: {k: round(float(v[0]), 4) for k, v in p.items()}  # noqa: E731
    def go(st_, a_, D_, tt, a, sd): f = F.fits(A, st_, tt, a, sd, F.ros(a)[c["readout"][f"{tt}_{a}"]], n); return F.mean(st_, f, *a_), F.mean(st_, f, *D_), [round(float(st_.ev(z, *a_)["total"][0]), 4) for z in f]
    own = go(st, one, D, "own", "own", (0,)); R["score"]["untrained"] = rd(own[0])
    for t in TT:
        P = {a: go(st, one, D, t, a, c["seeds"]) for a in c["teachers"][t]}; P["own"] = own; me = P[c["me"]]
        for a in c["teachers"][t]: R["score"][f"{t} {a}"], R["each seed"][f"{t} {a}"] = rd(P[a][0]), P[a][2]
        M = {a: ci(me[0], P[a][0], me[1], P[a][1]) for a in P if a != c["me"]}; R["minus"].update({f"{t} {c['me']} - {a}": v for a, v in M.items()})
        lo = lambda a: M[a]["total"][1]; x = c["txt"][t]; R["A"][t] = bool(min(lo(x), lo(x + "vr")) > -m); R["B"][t] = bool(min(lo(c["one"][t]), lo("own")) > 0)  # noqa: B023,E731
        T = teacher(t, n, dev)
        if T is None: assert dev; continue
        k0 = {u: ok[u] & np.isfinite(T[u]).all(1) for u in n}; s2 = F.Stat(st.fam, st.tsb, k0); o1, D2 = s2.ones(), s2.draws(F.NB, np.random.default_rng(9700)); f0 = [s2.fit({u: T[u].mean(1) for u in n})]; p0, b0 = F.mean(s2, f0, *o1), F.mean(s2, f0, *D2); R["teacher"][t] = {"rows": {u: int(k.sum()) for u, k in k0.items()}, "score": rd(p0)}
        for a in (c["me"], x): q = go(s2, o1, D2, t, a, c["seeds"]); R["teacher"][t][f"{a} - teacher"] = ci(q[0], p0, q[1], b0)
        R["C"][t] = bool(R["teacher"][t][f"{c['me']} - teacher"]["total"][1] > -MC)
    R["MAIN"] = bool(all(R["A"].values()) and all(R["B"].values())); R["C tested"] = R["MAIN"]; R["C PASS"] = bool(R["MAIN"] and len(R["C"]) == 2 and all(R["C"].values())); return R
if __name__ == "__main__":
    st_, kw = sys.argv[1], dict(z.split("=", 1) for z in sys.argv[2:])
    if st_ == "config": assert not Path(kw["out"]).exists(); config(kw)
    elif st_ == "tread": tread(kw["tt"])
    elif st_ == "read": read(kw["tt"], kw["arm"], int(kw["seed"]))
    elif st_ == "list": c = json.loads(Path(kw["cfg"]).read_text()); [print(t, a, s) for s in c["seeds"] for t in TT for a in c["teachers"][t]]
    elif st_ == "analyze":
        dev = kw.get("dev") == "1"; assert not Path(kw["out"]).exists(), "it runs once"; assert dev or all(f.exists() for f in FIRST), "the FIN2 analyses run first"; R = analyze(json.loads(Path(kw["cfg"]).read_text()), dev); Path(kw["out"]).write_text(json.dumps(R, indent=1))
        for g in ("score", "each seed", "minus", "teacher"): [print("FT", g, k, v) for k, v in R[g].items()]
        print("FT", "DEV" if dev else "TEST", {k: R[k] for k in ("A", "B", "C", "MAIN", "C PASS")}, flush=True)
    else: raise SystemExit("unknown stage")
