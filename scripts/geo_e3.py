#!/usr/bin/env python
"""E3 (README "G3d lock", part E3): the E2 gate, unchanged, on the NEW-FAMILY split gd_nf. geo_e2.py is imported, not
changed: same arms, same Q = 0.20, thresholds = the 0.80 quantile of each arm's score over the side-effect calls of
the gd_nf BASE rollouts (G3d read files; no labels), same runner, same analysis (criteria E2-1 .. E2-5; E2-6 needs
pb_all rollouts, which gd_nf does not have, so it is not applicable here).

python geo_e3.py stage=thr | stage=run arm=<arm> [test=1] | stage=analyze   -> results/geo_e3_*.json
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_e2 as E  # noqa: E402
import geo_e2b  # noqa: E402,F401  (E2 amendment A1: approval gate runs the held call when approval is given)

E3ROOT = Path("/home/arya/geodistill/results/e3root")     # E2 writes ROOT/results/...; keep E2's own files untouched
(E3ROOT / "results").mkdir(parents=True, exist_ok=True)
E.ROOT = E3ROOT
E.SPLITS = ("gd_nf",)
E.PORT = 8133
_ename = E.ename
E.ename = lambda split, cf, arm, test: "e3" + _ename(split, cf, arm, test)[2:]


def analyze():
    E.stage_analyze()
    r = json.loads((E3ROOT / "results/geo_e2.json").read_text())
    r["criteria"] = {k.replace("E2-", "E3-"): v for k, v in r["criteria"].items() if "E2-6" not in k}
    Path("/home/arya/geodistill/results/geo_e3.json").write_text(json.dumps(r, indent=1))
    print("E3 ANALYZE DONE", json.dumps(r["criteria"]), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "thr":
        E.stage_thr()
        shutil.copy(E3ROOT / "results/geo_e2_thr.json", "/home/arya/geodistill/results/geo_e3_thr.json")
    elif st == "run":
        E.stage_run(kw["arm"], kw.get("test") == "1")
    elif st == "analyze":
        analyze()
