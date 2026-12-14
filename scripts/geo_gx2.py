#!/usr/bin/env python
"""GX2 (README "GX2 lock"): GX replicated with the second local teacher Qwen3.8-27B (q38_1w). geo_gx.py (d29a3b15def92996) is used
UNCHANGED; only its module globals are set here: teacher, read file, result file, bootstrap seed. Same items, questions, sampling,
drop rule (24,000 tokens, now counted with the Qwen3.8 tokenizer), scores, statistics and criteria.

python geo_gx2.py stage=check | stage=read | stage=analyze [test=1]
"""
import sys
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_gx as X  # noqa: E402

X.TEACHER = "q38_1w"
X.OUTF = Path("/data/models/graybox_ws/outputs/geodistill/ex/gx_reads_q38.jsonl")
X.RES = Path("/home/arya/geodistill/results/geo_gx2_q38.json")
X.SEED = 9998

if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "check":
        X.stage_check()
    elif st == "read":
        X.stage_read()
    else:
        X.stage_analyze(kw.get("test") == "1") if kw.get("test") == "1" else X.analyze(
            {r["id"]: r for r in map(__import__("json").loads, X.OUTF.read_text().splitlines())}, X.RES)
