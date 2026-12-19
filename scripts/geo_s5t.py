#!/usr/bin/env python
"""S5T (README "S5R plan"): the pooled twin of the three-question read-out. Development.
t3 = ONE number per call, the mean risk angle of the SAME teacher answers to ck, premortem and harm (8 each) that g5 trains on, distilled on the verdict question, exactly as t5 (which pools all four questions).
python geo_s5t.py stage=data | train tt= seed= | read tt= seed= | analyze seeds=0,1,2 [test=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5 as S5, geo_s5r as R5, geo_set as S
_s = S5.slots; S5.slots = lambda arm: ["q0"] if arm == "t3" else _s(arm); SET = S5.chosen()[0]; K = [i for i, q in enumerate(SET) if q != R5.DROP]; SG = np.array([S5.CQ[S.CAND.index(q)][1] for q in SET])
def pooled(x, k): x = np.array(x); return float(np.pi - np.where(SG > 0, x, np.pi - x)[k].mean())
def stage_data():
    for tt in S5.TT:
        g, t = (json.loads((S5.folder(tt, a) / "g3c_data.json").read_text()) for a in ("g5", "t5")); d = max(abs(pooled(v["target"], list(range(len(SET)))) - t["calls"][k]["target"][0]) for k, v in g["calls"].items()); assert d < 1e-5 and g["train"] == t["train"] and g["val"] == t["val"], d      # the same formula gives t5 exactly
        for k, v in g["calls"].items(): t["calls"][k]["target"] = [round(pooled(v["target"], K), 6)]
        t["hp"] = dict(t["hp"], s5_arm="t3", s5_slots=["q0"]); f = S5.folder(tt, "t3") / "g3c_data.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(t)); print("S5T DATA", tt, "questions", [SET[i] for i in K], "calls", len(t["calls"]), "t5 check", d, flush=True)
def analyze(seeds, test=False):
    """S5R's analysis with the extra arm t3"""
    old = S5.ARMS; S5.ARMS = tuple(old) + ("t3",); src = Path(S5.__file__).read_text; n = '"v32": ["q0"]}[arm]'
    class P(type(Path())):
        def read_text(self, *a, **k): x = super().read_text(*a, **k); return x.replace(n, '"v32": ["q0"], "t3": ["q0"]}[arm]').replace('"harm", "v32", "g8"), V3.SP', '"harm", "v32", "g8", "t3"), V3.SP') if self.name == "geo_s5.py" else x
    R5.Path = P; R5.RES = "/home/arya/geodistill/results/geo_s5t"; R5.run(seeds, False, test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st = kw["stage"]
    if st == "data": stage_data()
    elif st == "train": S5.stage_train(kw["tt"], "t3", int(kw["seed"]), False)
    elif st == "read": S5.stage_read(kw["tt"], "t3", int(kw["seed"]), S5.SUITES)
    elif st == "analyze": analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")
