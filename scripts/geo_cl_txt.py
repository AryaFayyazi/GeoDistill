#!/usr/bin/env python
"""CLF (README "CLF plan"): runs the published text-student code (geo_s5d.py, geo_s5g.py, geo_txt_seeds.py; unchanged) with the teacher cl = Claude Haiku 5.5.
Added: the name of the teacher file, and the read suites are the ones of the validation score (without the external suites ex and ax, as in geo_clpool.py). Steps that these scripts start as new processes go through this file too.
python geo_cl_txt.py mod=geo_s5d stage=sft tt=cl | mod=geo_s5g ... | mod=geo_txt_seeds ... | stage=convert"""
import json, runpy, subprocess, sys
from pathlib import Path
S = Path("/home/arya/geodistill/scripts"); sys.path[:0] = [str(S), "/home/arya/geodistill/kit"]; ME = str(S / "geo_cl_txt.py")
import geo_bx as B  # noqa: E402
import geo_s5 as S5  # noqa: E402
B.TEACH = dict(B.TEACH, cl="claude_haiku55"); S5.SUITES = tuple(S5.SP) + ("tsb",); _run = subprocess.run
def run(cmd, *a, **k):
    p = Path(str(cmd[1])) if len(cmd) > 1 else Path("-"); return _run([cmd[0], ME, f"mod={p.stem}", *cmd[2:]] if p.parent == S and p.stem in ("geo_s5d", "geo_s5g", "geo_txt_seeds") else cmd, *a, **k)
subprocess.run = run
def convert():
    import geo_s5d as Q
    R = [json.loads(x) for x in open("/data/models/graybox_ws/outputs/geodistill/claude/clf_texts_haiku55.jsonl")]; D = Q.D0("cl")["calls"]; res = {r["id"]: {"a": r["a"], "ans": r["ans"]} for r in R}; assert set(res) == set(D), (len(res), len(D))
    import numpy as np; a = np.mean([[[y is not None for y in q] for q in v["ans"]] for v in res.values()], axis=(0, 2)); print("CLF TEXTS", len(res), "with a final answer, by question", a.round(3).tolist(), "calls usable", sum(all(Q.good(v)) for v in res.values())); assert (a > .9).all(); Q.tfile("cl").write_text(json.dumps(res)); print("wrote", Q.tfile("cl"))  # noqa: E702
if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["stage=convert"]: convert()
    else: m = [x for x in a if x.startswith("mod=")][0][4:]; assert m in ("geo_s5d", "geo_s5g", "geo_txt_seeds"); sys.argv = [str(S / f"{m}.py")] + [x for x in a if not x.startswith("mod=")]; runpy.run_path(str(S / f"{m}.py"), run_name="__main__")
