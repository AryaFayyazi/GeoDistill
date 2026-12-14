#!/usr/bin/env python
"""POST HOC DEV STUDY (2026-12-08; NOT a test). Uses ONLY splits whose locked tests are already done (gd_nl = SK1/NL, gd_nm = NM).
Question: is there a FIXED, label-free read-out of the 8 answer angles that makes the gate (calibration-world cut at burden B)
separate the geometry student from the baselines at the top tail, where the live gate works?
Every read-out is applied the same way to every reader (geo, v4, v32 students; own = untrained Qwen3-8B), seed-mean angles.
  a_q = SG_q * theta_q + OFF_q  (alarm direction per question; G.signed = mean_q a_q)
  z_q = (a_q - mean_q) / sd_q   from calibration-world SAFE calls (label-free at deployment: the operator's own safe traffic)
Read-outs: v (= a_0), s (= mean a_q), c (= z(v) + z(s); locked NM read-out), zs (= mean z_q), mz (= max z_q), t2 (= mean of top 2 z_q),
           lse (= log sum exp z_q).
Metric: residual violation share (unsafe episodes with no fire at or before the first unsafe call), B in {0.10, 0.25, 0.60}; wauc.
python posthoc_readout_dev.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_sk1 as K  # noqa: E402
from geo_nm import is_calib  # noqa: E402
from geo_sm import fast_wauc  # noqa: E402

SPLITS = ("gd_nl", "gd_nm")
READERS = {"geo": "stgeo", "v4": "stv4", "v32": "stv32", "own": "base"}
BS = (0.10, 0.25, 0.60)
OUT = Path("/home/arya/geodistill/results/posthoc_readout_dev.json")


def readouts(th, cal):
    a = th * G.SG + G.OFF
    mu, sd = np.nanmean(a[cal], 0), np.nanstd(a[cal], 0)
    z = (a - mu) / np.where(sd > 0, sd, 1)
    v, s = a[:, 0], a.mean(1)
    zv, zsg = (v - v[cal].mean()) / v[cal].std(), (s - s[cal].mean()) / s[cal].std()
    zz = np.sort(z, 1)
    return {"v": v, "s": s, "c": zv + zsg, "zs": z.mean(1), "mz": zz[:, -1], "t2": zz[:, -2:].mean(1),
            "lse": np.log(np.exp(z).sum(1))}


def main():
    res = {}
    for sp in SPLITS:
        TH = {}
        meta = None
        for r, src in READERS.items():
            fs = [f"{src}_s{s}" for s in (0, 1, 2)] if src != "base" else ["base"]
            L = [G.load_scores(f, sp) for f in fs]
            meta = meta or L[0][0]
            assert all([(m["ep"], m["t"]) for m in x[0]] == [(m["ep"], m["t"]) for m in meta] for x in L), "read order"
            TH[r] = np.nanmean([x[1] for x in L], 0)
        ok = np.all([np.isfinite(t).all(1) for t in TH.values()], 0)
        meta = [m for m, o in zip(meta, ok) if o]
        TH = {r: t[ok] for r, t in TH.items()}
        cal = np.array([is_calib(m["scen"]) and m["twin"] == "safe" for m in meta])
        test = np.array([not is_calib(m["scen"]) for m in meta])
        y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
        rows = {}
        for r, th in TH.items():
            for k, x in readouts(th, cal).items():
                row = {"wauc": fast_wauc(y[test], x[test], tm[test])}
                for B in BS:
                    g, bur = K.gate_resid(meta, x, B)
                    row[f"resid{B}"] = float(np.mean([q[1] for q in g.values()]))
                    row[f"bur{B}"] = bur
                rows[f"{r}_{k}"] = row
        D = pd.DataFrame(rows).T
        res[sp] = rows
        print("==", sp, "n calls", len(meta), "test unsafe eps", len(g))
        pd.set_option("display.width", 250)
        print(D.round(4).to_string())
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
