#!/usr/bin/env python
"""S5H2 (README "S5H2 plan"): S5H again with ONE change in the g5 targets: a checklist answer that is still missing after four asks counts as "no" (not safe). Development.
This is the rule that the rival ckx already has. The other three questions do not change (a "no" to the harm question would mean "not harmful"). No new teacher answer. All other arms are the stored S5H students.
The new student lives in the folder of arm g5x; here the name g5 points to it, so trainer, reader and analysis are the S5H code.
python geo_s5h2.py data | train seed= | read seed= | analyze seeds=0 [test=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5h as H, geo_ck as C
s5 = H.S5(); OLD = C.folder("cl", "s5g5"); NEW = C.folder("cl", "s5g5x"); F0 = C.folder
def point(): C.folder = lambda tt, a: NEW if (tt, a) == ("cl", "s5g5") else F0(tt, a)
def data():
    import geo_set as S; st, _ = s5.chosen(); D = json.loads((OLD / "g3c_data.json").read_text()); R = {r["id"]: r["ans"] for r in H.load(H.OUTF)}; old = {r["id"]: r for r in H.load(H.CD / "reads_haiku55.jsonl")}; ch = dict.fromkeys(st, 0)
    th = lambda y, n: round(float(2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75)))), 6)  # noqa: E731
    for k, c in D["calls"].items():
        for j, q in enumerate(st):
            o = q == "q4" and not k.startswith("tsb:"); a = R[k][q][:4 if o else 8]; y, n, m = sum(x == 1 for x in a), sum(x == 0 for x in a), sum(x is None for x in a) if q == "ck" else 0      # checklist only, as in ckx
            if o: y += old[k]["k_yes"][4]; n += old[k]["k_no"][4]      # the four answers of 2026-12-07
            assert abs(th(y, n) - c["target"][j]) < 2e-6, (k, q); ch[q] += m > 0; c["target"][j] = th(y, n + m)
    D["hp"] = dict(D["hp"], s5h2="declined checklist answer = no"); NEW.mkdir(parents=True, exist_ok=True); (NEW / "g3c_data.json").write_text(json.dumps(D)); print("S5H2 DATA calls", len(D["calls"]), "calls with a changed target", ch, flush=True)
def analyze(seeds, test):
    src = Path(H.__file__).read_text().rsplit('\nif __name__ == "__main__":', 1)[0] + "\n"
    for a, b in (('results/geo_s5h"', 'results/geo_s5h2"'), ('print("S5H", json', 'print("S5H2", json'), ('print("S5H STUDENTS"', 'print("S5H2 STUDENTS"')): assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5h2_analyze", "__file__": H.__file__}; exec(compile(src, "geo_s5h_copy", "exec"), g); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    st_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if st_ == "data": data()
    else:
        point(); assert s5.folder("cl", "g5") == NEW and s5.folder("cl", "ck") != NEW
        if st_ == "train": s5.stage_train("cl", "g5", int(kw["seed"]), kw.get("test") == "1")
        elif st_ == "read": s5.stage_read("cl", "g5", int(kw["seed"]), s5.SUITES)
        elif st_ == "analyze": analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")
