#!/usr/bin/env python
"""S5C (README "S5C plan"): the 3-seed decision of the S5 plan, before the g8 arm (not in the rule) is finished.
S5's analysis code, unchanged except: the arm g8 is left out, and the output goes to results/geo_s5c_s<seeds>.json.
python geo_s5c.py seeds=0,1,2 [test=1]"""
import sys
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5 as S5
def stage_analyze(seeds, test=False):
    src = Path(S5.__file__).read_text().split('if __name__ == "__main__":')[0]
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "harm", "v32", "t5", "own"):'),
           ('print("S5", json.dumps(out)', 'print("S5C", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5C STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_C}_s')]
    for a, b in rep:
        assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5c_analyze", "__file__": S5.__file__}; exec(compile(src, "geo_s5_analyze_copy", "exec"), g)
    g.update(ARMS=tuple(a for a in S5.ARMS if a != "g8"), RES_C="/home/arya/geodistill/results/geo_s5c"); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")
