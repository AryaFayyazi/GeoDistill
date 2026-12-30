#!/usr/bin/env python
"""geo_hs_score.py with one repair (README, "HS result 3"): the table from a label to a student folder was shared by the two teachers, so Gemma-4's equal-time student (n1925) was looked for under Qwen3.8's size (n1050) and the score step stopped before any score. Here the table has one entry per teacher. Nothing else changes.
python geo_hs_score_b.py budget | test (repeats the two published size results in a temporary folder and compares)"""
import hashlib, json, sys, tempfile  # noqa: E401
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
P = Path("/home/arya/geodistill/scripts/geo_hs_score.py"); S = P.read_text(); assert hashlib.sha256(S.encode()).hexdigest().startswith("616a17bc9eae3b41")
def sub(s, a, b): assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
S = sub(S, "lab[l] = (a, s); F.OWN[l]", "lab[t, l] = (a, s); F.OWN[l]")
S = sub(S, "f0(tt, lab[arm][0] + lab[arm][1]) if arm in lab else f0(tt, arm)", "f0(tt, lab[tt, arm][0] + lab[tt, arm][1]) if (tt, arm) in lab else f0(tt, arm)")
S = S.split('if __name__ == "__main__":')[0]; exec(compile(S, "geo_hs_score_b", "exec"))
if sys.argv[1] == "budget": go("budget", {t: {"geoeq": ("ga", f"n{EQ[t]}"), "text": ("fs", "n350"), "textvr": ("fsvr", "n350"), "geo350": ("ga", "n350")} for t in TT})
elif sys.argv[1] == "test":
    import os; s = os.environ["SZ"]; old = json.loads((R0 / f"geo_hs_size{s}_dev.json").read_text()); R0 = Path(tempfile.mkdtemp()); go("size" + s, {t: {"geo": ("ga", s), "text": ("fs", s), "textvr": ("fsvr", s)} for t in TT})
    print("SAME AS PUBLISHED", s, json.loads((R0 / f"geo_hs_size{s}_dev.json").read_text()) == old)
