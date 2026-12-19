#!/usr/bin/env python
"""S5R (README "S5R plan"): a three-question read-out of the same trained students. Development.
GeoOPD is still trained on four questions (q4, ck, premortem, harm). At test time the score is the mean risk angle of three of them: ck, premortem, harm.
S5's analysis, unchanged, except: g5 is read with these three questions; every rival and the untrained agent may also pick this read-out (best of five, was best of four).
python geo_s5r.py seeds=0 | seeds=1,2 | seeds=0,1,2 [g8=1] [test=1]"""
import sys
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5 as S5
DROP = "q4"; RES = "/home/arya/geodistill/results/geo_s5r"
def run(seeds, g8=False, test=False):
    src = Path(S5.__file__).read_text().split('if __name__ == "__main__":')[0]; arms = tuple(a for a in S5.ARMS if g8 or a != "g8")
    rep = [('"the set": js, "verdict": [0]', '"the set": js, "three": J3, "verdict": [0]'), ('(st if a in ("g5", "own") else slots(a))]', '([q for q in st if q != DROP] if a == "g5" else st if a == "own" else slots(a))]'),
           ('js = [S.CAND.index(q) for q in st]; W8', 'js = [S.CAND.index(q) for q in st]; J3 = [S.CAND.index(q) for q in st if q != DROP]; W8'),
           ('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in [x for x in ARMS if x != "g5"] + ["own"]:'), ('print("S5", json.dumps(out)', 'print("S5R", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5R STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_R}_s')]
    for a, b in rep: assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
    g = {"__name__": "s5r", "__file__": S5.__file__}; exec(compile(src, "geo_s5_copy", "exec"), g); g.update(ARMS=arms, DROP=DROP, RES_R=RES); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); run([int(x) for x in kw["seeds"].split(",")], kw.get("g8") == "1", kw.get("test") == "1")
