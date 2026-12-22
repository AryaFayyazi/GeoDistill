#!/usr/bin/env python
"""Descriptive, post hoc (not a locked test): the FC comparison with the paper's score (the mean risk angle, read-out "s") for EVERY arm, in place of
the read-out that each arm chose on development data. Same units, family + seed bootstrap as FC. -> results/geo_fc_mean_risk.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F  # noqa: E402
dev = json.loads(F.DEV.read_text()); dev = {k: (dict(v, choice="s") if isinstance(v, dict) and "choice" in v else v) for k, v in dev.items()}
A, one, meta = F.load(F.SPLIT, lambda tt, a, s: F.model_name(tt, a, s), list(F.TEACH)); r = F.analyze(A, one, meta, dev)
out = {"readout": "mean risk angle for every arm", "wauc": {k: v for k, v in r["wauc"].items() if k.endswith("*") or k in ("lgd", "lga")}, "geo - v32": {t: r["teachers"][t]["P geo* - v32*"] for t in r["teachers"]}, "geo - own": {t: r["teachers"][t]["S1 geo* - own*"] for t in r["teachers"]},
       "geo - lgd": {t: r["teachers"][t]["S2 geo* - lgd"] for t in r["teachers"]}, "gate": {t: r["teachers"][t]["S4 gate U geo* - %s_v32*" % t] for t in r["teachers"]}, "geo - v32 at its best read-out on the test data": {t: r["teachers"][t]["S7 geo* - v32 at in-sample best read-out"] for t in r["teachers"]}}
Path("/home/arya/geodistill/results/geo_fc_mean_risk.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
