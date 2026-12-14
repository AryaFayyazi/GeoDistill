#!/usr/bin/env python
"""Descriptive, post hoc (not a locked test): FC geo* - own at the untrained agent's in-sample best read-out (s, an oracle
choice for the baseline), with the same family + seed bootstrap as FC. Re-runs geo_fc.analyze with only own's read-out
choice changed. Run: python geo_fc_ownbest.py -> results/geo_fc_ownbest.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F  # noqa: E402

dev = json.loads(F.DEV.read_text())
dev["own"] = dict(dev["own"], choice="s")
A, one, meta = F.load(F.SPLIT, lambda tt, a, s: F.model_name(tt, a, s), list(F.TEACH))
r = F.analyze(A, one, meta, dev)
out = {"own_readout": "s (in-sample best on gd_fc)", "own_s_wauc": r["wauc"]["own*"],
       "geo* - own_s": {tt: r["teachers"][tt]["S1 geo* - own*"] for tt in r["teachers"]},
       "gate U geo* - own_s": {tt: r["teachers"][tt]["S4 gate U geo* - own*"] for tt in r["teachers"]},
       "gate U own_s": r["teachers"]["cl"]["S4 gate U (mean residual over B 0.05, 0.10, 0.25)"]["own*"]}
Path("/home/arya/geodistill/results/geo_fc_ownbest.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out)[:1500])
