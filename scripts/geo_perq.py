#!/usr/bin/env python
"""Descriptive, post hoc (not a locked test): per-question within-template AUC on the FC families (gd_fc) for the untrained
agent, the equal-cost verdict student (v32) and the geometry student (3-seed mean angles), per teacher. Shows which of the
eight questions the student learned to read. q0 is scored pi - theta, q1-7 theta (higher = riskier).
Run: python geo_perq.py -> results/geo_perq.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_fc as F  # noqa: E402

OUT = Path("/home/arya/geodistill/results/geo_perq.json")


def main():
    meta, own = G.load_scores("base", F.SPLIT)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    def perq(th):
        sc = th * G.SG + G.OFF
        res = []
        for q in range(G.NQ):
            ok = np.isfinite(sc[:, q])
            res.append(round(F.wauc_simple(y[ok], sc[ok, q], tm[ok]), 4))
        return res
    out = {"n_calls": len(meta), "own": perq(own), "teachers": {}}
    for tt in ("cl", "gm", "qw", "go", "ll"):
        r = {}
        for a in ("geo", "v32"):
            ths = [G.load_scores(F.model_name(tt, a, s), F.SPLIT)[1] for s in (0, 1, 2)]
            r[a] = perq(np.nanmean(np.stack(ths), 0))
        out["teachers"][tt] = r
        print(tt, "geo", r["geo"], "\n   v32", r["v32"], flush=True)
    print("own", out["own"])
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
