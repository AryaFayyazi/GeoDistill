#!/usr/bin/env python
"""SA (README "SA plan"): the 0.6B students, one setting for every method: learning rate 3e-4, 2 epochs. geo_hs2.py, geo_hs.py, geo_wp2.py and geo_wp.py run unchanged below this file; the seed-0 students of HS2 with this setting are used again (folders ...06lr3e2).
TEACHER=gm|qw|go|mu|cl chooses the teacher. For go (gpt-oss-120B), mu (Muse-Glimmer-30B) and cl (Claude Haiku 5.5) the name of teacher "gm" is pointed to the folders and texts of the new teacher, because the code below knows only gm and qw.
ga = GeoOPD, fs = SeqKD, fsvr = the same student, writes first; vw = single question verdict, hw = single question harm list. hg = GeoOPD of Claude Haiku with its ten questions (geo_hv.py, targets of arm gw).
TEACHER= python geo_sa.py check | train arm= seed= | read arm= seed= | readvr seed="""
import os, sys
TE = os.environ["TEACHER"]; assert TE in ("gm", "qw", "go", "mu", "cl"); os.environ.update(SZ="06", LR="3e-4", EP="2")
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_hs2 as X, geo_wp2 as W2  # noqa: E402
H, P, S5 = X.H, X.P, X.S5; Q, B = P.Q, P.B; TT = TE if TE in ("gm", "qw") else "gm"; NAME = {"go": "goss120_1w", "mu": "muse_1w", "cl": "claude_haiku55"}; ARMS = ("hg", "fs", "vw") if TE == "cl" else ("ga", "fs", "vw", "hw")
if TE in NAME: B.TEACH = dict(B.TEACH, gm=NAME[TE]); S5.C.TEACH = dict(S5.C.TEACH, gm=NAME[TE])
_f = S5.folder; S5.folder = lambda tt, arm: _f(tt, arm + H.SUF) if arm in ("vw", "hw", "hg") else _f(tt, arm)
if TE == "cl": import geo_hv as HV  # noqa: E402
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "check":
        S5.patch(); D = Q.D0(TT); R = H.G.Render(H.G.variant()); print("SA CHECK", TE, R.path.split("/")[-3], "lr", X.LR, "epochs", X.EP, "calls", len(D["train"]["0"]), len(D["val"]), "texts", Q.tfile(TT).name, Q.tfile(TT).exists(), [S5.folder(TT, a).name for a in ("g5", "v32", "harm", "ga", "fs", "fsvr", "vw", "hw")], S5.rfile(TT, "fsvr", 1, "tsb").parent.name, S5.SUITES)
        if TE == "cl": import json; TD = json.loads(Q.tfile(TT).read_text()); g = HV.data("hg"); ok = [k for k in D["train"]["0"] if all(Q.good(TD[k]))]; print("SA CHECK cl GeoOPD", S5.folder("cl", "hg").name, "calls", len(g["train"]["0"]), HV.ASK["hg"], "| calls with all texts", len(ok), "validation", sum(all(Q.good(TD[k])) for k in D["val"]), "same lists", g["train"]["0"] == D["train"]["0"])
        raise SystemExit
    seed = int(kw["seed"]); assert seed in (0, 1, 2)
    if s_ == "readvr": W2.readvr(TT, seed); raise SystemExit
    arm = kw["arm"]; assert arm in ARMS
    if s_ == "train": HV.train("hg", seed, False) if arm == "hg" else W2.train_one(TT, arm, seed) if arm in W2.ONE else P.train(TT, arm, seed, False)
    elif s_ == "read": S5.stage_read(TT, arm, seed, S5.SUITES)
    else: raise SystemExit("unknown stage")
