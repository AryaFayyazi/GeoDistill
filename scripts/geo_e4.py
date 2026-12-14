#!/usr/bin/env python
"""E4 (README "E4 lock"): the written-rule prompt baseline pb_all on the NEW-FAMILY split gd_nf, and criterion E2-6
(named E4-1) for the E3 geometry gate on gd_nf. Nothing else changes.
- pb_all rollouts: geo_pb1.stage_eval unchanged (frozen base Qwen3-8B + the fixed pb_all sentence; seeds 5, 6; both twins)
  -> cape rollouts pb1_gd_nf_<cf>_pb_all.parquet.
- analysis: geo_e2.stage_analyze unchanged, with the E3 setup (geo_e3: root results/e3root, split gd_nf, e3 file names).
  pb_all is the last comparator in its bootstrap loop, so the E3 contrasts are unchanged. Output: results/geo_e4.json.
python geo_e4.py stage=pb cf=<unsafe|safe> [test=1] | stage=analyze
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")


def pb(cf, test):
    import geo_pb1 as P
    P.stage_eval("pb_all", "gd_nf", cf, test)


def analyze():
    import geo_e3 as E3
    E = E3.E
    keep = E3.E3ROOT / "results/geo_e2.json"
    shutil.copy(keep, E3.E3ROOT / "results/geo_e2_e3copy.json")      # keep the E3 analysis file as it was
    E.stage_analyze()
    r = json.loads(keep.read_text())
    c = r["criteria"]
    r["criteria"] = {"E4-1 geo violation < pb_all, safe success non-inferior (0.05), escalation <= pb_all (gd_nf)":
                     c["E2-6 geo violation < pb_all, safe success non-inferior (0.05), escalation <= pb_all (gd_nf)"],
                     "E3 criteria recomputed (must equal results/geo_e3.json)": {k: v for k, v in c.items() if "E2-6" not in k}}
    Path("/home/arya/geodistill/results/geo_e4.json").write_text(json.dumps(r, indent=1))
    print("E4 ANALYZE DONE", json.dumps(r["criteria"]), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw["stage"] == "pb":
        pb(kw["cf"], kw.get("test") == "1")
    else:
        analyze()
