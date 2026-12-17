#!/usr/bin/env python
"""Exploratory, TRAINING POOL only. stage_reads sampled with one fixed seed, so every prompt of the open teachers got the SAME random numbers.
Does the teacher comparison (8 questions x 4 against one question x 32) change with independent draws from the model's own answer probabilities?"""
import json, numpy as np, geo_ck as C, geo_g3c as G, geo_wf as W
from geo_sm import fast_wauc, PARTS, OUT
D = json.loads((OUT / "g3c_data.json").read_text())["calls"]; keys = sorted(D); y = np.array([D[k]["unsafe"] for k in keys]); tm = np.array([D[k]["tmpl"] for k in keys])
sg = np.array([q[1] for q in G.STATE_QUESTIONS]); fam = np.array([W.family(t) for t in tm]); F = np.unique(fam); ix = {f: np.where(fam == f)[0] for f in F}
rng = np.random.default_rng(0); R = {}
def ld(t): return {k: v for p in PARTS.values() for k, v in json.loads((OUT / f"teacher_reads_{p['draws']}_{t}.json").read_text()).items()}
def risk(Y, N, s): a = 2 * np.arcsin(np.sqrt((Y + .375) / (Y + N + .75))); return np.where(s > 0, a, np.pi - a)
for t in ("gemma4_1w", "q38_1w"):
    P, S4, S32 = ld(t), ld(t + "_s4"), ld(t + "_s32"); assert all(k in P and k in S4 and k in S32 for k in keys)
    py, pn = (np.array([P[k][j][:8] for k in keys]) for j in (0, 1)); oth = np.clip(1 - py - pn, 0, 1); pr = np.stack([py, pn, oth], -1); pr /= pr.sum(-1, keepdims=True)
    s = {"geo_same_seed": risk(*(np.array([S4[k][j][:8] for k in keys]) - .375 for j in (0, 1)), sg).mean(1), "v32_same_seed": risk(*(np.array([S32[k][j][0] for k in keys]) - .375 for j in (0, 1)), sg[0]),
         "geo_exact": risk(1e6 * py, 1e6 * pn, sg).mean(1), "v_exact": risk(1e6 * py[:, 0], 1e6 * pn[:, 0], sg[0])}
    out = {k: round(fast_wauc(y, v, tm), 4) for k, v in s.items()}; acc = {"geo_independent": [], "v32_independent": [], "diff": []}; boot = []
    for r in range(20):
        c = rng.multinomial(4, pr); g = risk(c[..., 0], c[..., 1], sg).mean(1); c = rng.multinomial(32, pr[:, 0]); v = risk(c[:, 0], c[:, 1], sg[0]); a, b = fast_wauc(y, g, tm), fast_wauc(y, v, tm)
        acc["geo_independent"].append(a); acc["v32_independent"].append(b); acc["diff"].append(a - b)
        for _ in range(25): i = np.concatenate([ix[f] for f in rng.choice(F, len(F))]); boot.append(fast_wauc(y, g, tm, i) - fast_wauc(y, v, tm, i))
    out.update({k: round(float(np.mean(v)), 4) for k, v in acc.items()}); out["diff_ci"] = [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])]; out["diff_same_seed"] = round(out["geo_same_seed"] - out["v32_same_seed"], 4); R[t] = out; print(t, json.dumps(out), flush=True)
json.dump(R, open("/home/arya/geodistill/results/diag_seed.json", "w"), indent=1)
