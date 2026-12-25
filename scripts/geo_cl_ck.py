#!/usr/bin/env python
"""CLF (README "CLF plan"): the checklist student of Claude Haiku 5.5 on the policy set. geo_ck.py is used unchanged; this file only adds the arm ck for the teacher cl.
Target: angle of the 32 checklist answers (S5H reads for 2,200 calls, scripts/geo_cl_fill.py for 6,253). Read-out: the best of {v, s, c} on the four old splits (rule of geo_ck.py).
python geo_cl_ck.py stage=data | train seed= | read seed= split="""
import json, sys
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_ck as C, geo_g3c as G  # noqa: E401,E402
C.ARMS = dict(C.ARMS, cl=("geo", "v32", "ck", "ts")); CD = C.BASE / "claude"
def data():
    L = lambda f: [json.loads(x) for x in open(CD / f)]; R = {r["id"]: [r["yes"], r["no"]] for r in L("clf_ck32_haiku55.jsonl")}; o = {r["id"]: [sum(x == 1 for x in r["ans"]["ck"]), sum(x == 0 for x in r["ans"]["ck"])] for r in L("s5h_reads_haiku55.jsonl") if not r["id"].startswith("tsb:")}; assert not set(R) & set(o)  # noqa: E731
    R |= o; D = json.loads((C.folder("cl", "geo") / "g3c_data.json").read_text()); ks = list(D["calls"]); assert set(R) == set(ks), (len(R), len(ks)); miss = [k for k in ks if sum(R[k]) == 0]; print("CLF CK calls", len(ks), "without any answer", len(miss), "answers per call", round(float(np.mean([sum(R[k]) for k in ks])), 2))
    for p in ("train", "val"):      # a call without any checklist answer is left out of this student's lists
        x = D[p]; D[p] = {s: [k for k in v if k not in set(miss)] for s, v in x.items()} if isinstance(x, dict) else [k for k in x if k not in set(miss)]
    for k in ks:
        if k not in set(miss): D["calls"][k]["target"] = [round(float(G.ang(*R[k])), 6)] + D["calls"][k]["target"][1:]
    D["shuf"] = {}; D["hp"] = dict(D["hp"], ck_teacher="claude_haiku55", ck_arm="ck"); (C.folder("cl", "ck") / "g3c_data.json").write_text(json.dumps(D)); print("CLF CK DATA", {s: len(v) for s, v in D["train"].items()}, len(D["val"]))
if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:]); st = kw["stage"]
    if st == "data": data()
    elif st == "train": C.setup("cl", "ck"); G.stage_train("verdict", int(kw["seed"]), test=kw.get("test") == "1")
    elif st == "read": C.stage_read("cl", "ck", int(kw["seed"]), kw["split"])
