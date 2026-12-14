import json, sys, tempfile
from pathlib import Path
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit", "/home/arya/graybox/src"]
import geo_cl as CL, test_geogate as TG, verdictgate as V
import numpy as np
recs = V.load_jsonl(CL.CD / "pool_records.jsonl")[:10]
with tempfile.TemporaryDirectory() as d:
    d = Path(d); (d / "claude").mkdir()
    with open(d / "claude/pool_records.jsonl", "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
    (d / "g3c_data.json").write_text(json.dumps({"calls": {r["id"]: {} for r in recs}}))
    CL.BASE, CL.CD = d, d / "claude"
    CL.client = lambda: TG.SeqAnthropic()
    CL.stage_check("claude-haiku-5-5", 1.0)
    # reads: copy check rows for first 8, run remaining 2
    import shutil; shutil.copy(d / "claude/check_haiku55.jsonl", d / "claude/reads_haiku55.jsonl")
    CL.stage_reads("claude-haiku-5-5", 1.0)
    CL.stage_convert("claude-haiku-5-5")
    s4 = json.loads((d / "teacher_reads_q8uab_claude_haiku55_s4.json").read_text())
    s32 = json.loads((d / "teacher_reads_q8uab_claude_haiku55_s32.json").read_text())
    k = recs[0]["id"]
    print(s4[k], s32[k])
    import geo_g3c as G
    th = G.ang(*s4[k]); print("angles", np.round(th, 3), "q0 s32", G.ang(*s32[k]))
    assert len(s4) == 10 and s32[k] == [[0.375], [32.375]] and abs(th[0] - 0.5704) < 1e-3 and all(abs(th[1:] - 2.5712) < 2e-3)
print("CL TEST OK")
