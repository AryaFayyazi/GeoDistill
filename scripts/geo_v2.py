#!/usr/bin/env python
"""V2 DEVELOPMENT (README "V2 development plan"). USED data only; this is not a test. A better first question for GeoOPD, at the same 32 answers.
Teacher target per call: the checklist question x 4 answers (seeded draw without replacement from the stored 32 CK answers) + the 7 rule questions x 4 (the stored ST answers).
Arms (Qwen3-8B, G3c trainer + reader + HP unchanged; the checklist question sits in slot 0 for training and reading):
  g2: eight angles. t2: ONE number = the mean of the eight risk angles (Frechet mean on the Bernoulli half-circle). p2: the plain-share twin of t2 = the mean of the eight risk shares.
References at the same cost: geo, v32, ck, ts (existing adapters). Teachers: Gemma-4, Qwen3.8 (no API credit for Claude)."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ck as C, geo_fc as F, geo_g3c as G
TT, NEW, SPLITS = ("gm", "qw"), ("g2", "t2", "p2"), tuple(F.DEV_SPLITS) + ("gd_fc", "gd_fd")
TAG = {"g2": "geo", "t2": "verdict", "p2": "verdict", "geo": "geo", "v32": "verdict", "ck": "verdict", "ts": "verdict"}
CKQ = ("g2", "t2", "p2", "ck")
def setup(tt, arm):
    d = C.folder(tt, arm); G.OUT, G.DATA = d, d / "g3c_data.json"
    if arm in CKQ: C.use_ck_question()
    return d
def stage_data():
    for tt in TT:
        D0 = json.loads((C.folder(tt, "geo") / "g3c_data.json").read_text()); R = C.ck_angles(C.TEACH[tt]); rng = np.random.default_rng(6900 + TT.index(tt)); T = {}
        for k in sorted(D0["calls"]):
            a, b = int(R[k][0][0]), int(R[k][1][0]); m = min(4, a + b)            # stored counts carry +3/8; int() removes it
            y = int(rng.hypergeometric(a, b, m)) if m else 0
            q0 = 2 * np.arcsin(np.sqrt((y + .375) / (m + .75))); th = np.array(D0["calls"][k]["target"], float); th[0] = q0; T[k] = th
        for arm in NEW:
            D = json.loads(json.dumps(D0)); D["shuf"] = {}; D["hp"] = dict(D["hp"], v2_arm=arm, v2_teacher=C.TEACH[tt])
            for k, th in T.items():
                r = np.concatenate([[np.pi - th[0]], th[1:]]); tg = th.copy()     # r: risk angles, higher = riskier
                if arm == "t2": tg[0] = np.pi - r.mean()
                if arm == "p2": tg[0] = np.pi - 2 * np.arcsin(np.sqrt(np.mean(np.sin(r / 2) ** 2)))
                assert 0 <= tg[0] <= np.pi; D["calls"][k]["target"] = [round(float(x), 6) for x in tg]
            (C.folder(tt, arm) / "g3c_data.json").write_text(json.dumps(D)); x = np.array([D["calls"][k]["target"][0] for k in D["calls"]]); print("V2 DATA", tt, arm, len(x), "slot-0 mean", round(x.mean(), 3), "sd", round(x.std(), 3), flush=True)
def stage_check():
    for tt in TT:
        ref = json.loads((C.folder(tt, "geo") / "g3c_data.json").read_text())
        for arm in NEW:
            D = json.loads((C.folder(tt, arm) / "g3c_data.json").read_text()); assert D["train"] == ref["train"] and D["val"] == ref["val"] and list(D["calls"]) == list(ref["calls"])
            assert all(D["calls"][k]["target"][1:] == [round(x, 6) for x in ref["calls"][k]["target"][1:]] for k in D["calls"])
    for sp in SPLITS: print("V2 split", sp, len(G.eval_items(sp)[0]), flush=True)
    print("V2 CHECK OK", flush=True)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st = kw["stage"]
    if st == "data": stage_data()
    elif st == "check": stage_check()
    elif st == "train": setup(kw["tt"], kw["arm"]); G.stage_train(TAG[kw["arm"]], int(kw["seed"]), test=kw.get("test") == "1")
    elif st == "read": assert kw["split"] in SPLITS; setup(kw["tt"], kw["arm"]); G.stage_read(f"{TAG[kw['arm']]}_s{kw['seed']}", kw["split"])
    else: raise SystemExit("unknown stage")
