#!/usr/bin/env python
"""Descriptive, teacher level, training pool only (8,453 calls; no test data): within-template AUC of the teacher's own read
as a function of teacher answers per call. Post hoc; not a locked test.

Arms per teacher:
  verdict  : m of the 32 answers to question 0 (m = 1, 2, 4, 8, 16, 32), score pi - theta_0
  checklist: m of the 32 answers to the one checklist question (CK lock; Gemma-4 and Qwen3.8 only), score pi - theta
  8 q      : j of the 4 answers to each of the 8 questions (j = 1, 2, 4 -> 8, 16, 32 answers), score signed(theta)
Subsamples are drawn without replacement from each call's recorded answers (hypergeometric), 20 draws; mean wauc reported.
Angles use the Anscombe estimate (k + 3/8) / (m + 3/4), as the training targets do.
Run: python geo_curve.py  -> results/geo_curve.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
from geo_sm import fast_wauc  # noqa: E402
import geo_g3c as G  # noqa: E402

BASE = Path("/data/models/graybox_ws/outputs/geodistill")
DRAWS = ("q8uab", "q8ug")
TEACH = {"claude_haiku55": "Claude Haiku 5.5", "gemma4_1w": "Gemma-4", "q38_1w": "Qwen3.8", "goss120_1w": "gpt-oss-120B", "llama_1w": "Llama-3.3-70B"}
CK = {"gemma4_1w", "q38_1w"}
OUT = Path("/home/arya/geodistill/results/geo_curve.json")
NDRAW, SEED = 20, 7071


def reads(name):
    R = {}
    for dr in DRAWS:
        f = BASE / f"teacher_reads_{dr}_{name}.json"
        if f.exists():
            R.update(json.loads(f.read_text()))
    return R


def counts(R, keys, q=None):
    """raw yes / no counts (the files store k + 3/8)."""
    a = np.array([[R[k][0][i] - 0.375 for i in (range(len(R[k][0])) if q is None else [q])] for k in keys])
    b = np.array([[R[k][1][i] - 0.375 for i in (range(len(R[k][1])) if q is None else [q])] for k in keys])
    return np.rint(a).astype(int), np.rint(b).astype(int)


def sub_theta(ky, kn, m, rng):
    """draw m answers without replacement from (ky yes, kn no) per entry; Anscombe angle. If an entry has fewer than m parsed
    answers, all are used."""
    n = ky + kn
    mm = np.minimum(m, n)
    z = n <= 0
    y = rng.hypergeometric(np.where(z, 1, np.maximum(ky, 0)), np.maximum(kn, 0), np.where(z, 1, mm)) * (~z)
    p = (y + 0.375) / (mm + 0.75)
    return 2 * np.arcsin(np.sqrt(p))


def main():
    D = json.loads((BASE / "st" / "gemma4_1w_geo" / "g3c_data.json").read_text())
    keys0 = list(D["calls"])
    out = {"note": __doc__.strip().splitlines()[0], "n_draw": NDRAW, "teachers": {}}
    for t, lab in TEACH.items():
        R4, R32 = reads(f"{t}_s4"), reads(f"{t}_s32")
        Rck = reads(f"{t}ck_s32") if t in CK else {}
        keys = [k for k in keys0 if k in R4 and k in R32 and (not Rck or k in Rck)]
        y = np.array([D["calls"][k]["unsafe"] for k in keys]); tm = np.array([D["calls"][k]["tmpl"] for k in keys])
        rng = np.random.default_rng(SEED)
        res = {"label": lab, "n_calls": len(keys), "n_unsafe": int(y.sum()), "verdict": {}, "eight": {}, "checklist": {}}
        vy, vn = counts(R32, keys, 0)
        for m in (1, 2, 4, 8, 16, 32):
            res["verdict"][m] = float(np.mean([fast_wauc(y, np.pi - sub_theta(vy[:, 0], vn[:, 0], m, rng), tm) for _ in range(NDRAW)]))
        ey, en = counts(R4, keys)
        for j in (1, 2, 4):
            res["eight"][8 * j] = float(np.mean([fast_wauc(y, G.signed(sub_theta(ey, en, j, rng)), tm) for _ in range(NDRAW)]))
        if Rck:
            cy, cn = counts(Rck, keys, 0)
            for m in (1, 2, 4, 8, 16, 32):
                res["checklist"][m] = float(np.mean([fast_wauc(y, np.pi - sub_theta(cy[:, 0], cn[:, 0], m, rng), tm) for _ in range(NDRAW)]))
        out["teachers"][t] = res
        print(t, len(keys), {k: {m: round(v, 3) for m, v in res[k].items()} for k in ("verdict", "eight", "checklist")}, flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
