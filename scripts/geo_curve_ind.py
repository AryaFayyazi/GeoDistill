#!/usr/bin/env python
"""Figure data, TRAINING POOL only: geo_curve.json with INDEPENDENT draws for the two open teachers whose exact answer probabilities are stored (the stored samples
of the open teachers share one random seed). Mean AUC over 20 draws per point. Also: eight questions x n against 32 verdicts, with a family bootstrap. -> results/geo_curve_ind.json"""
import json, numpy as np, geo_ck as C, geo_g3c as G, geo_wf as W
from geo_sm import fast_wauc, PARTS, OUT
D = json.loads((OUT / "g3c_data.json").read_text())["calls"]; keys = sorted(D); y = np.array([D[k]["unsafe"] for k in keys]); tm = np.array([D[k]["tmpl"] for k in keys]); sg = np.array([q[1] for q in G.STATE_QUESTIONS])
fam = np.array([W.family(t) for t in tm]); F = np.unique(fam); ix = {f: np.where(fam == f)[0] for f in F}; rng = np.random.default_rng(0); cv = json.load(open("/home/arya/geodistill/results/geo_curve.json")); cv["comparison"] = {}
def ld(t): return {k: v for p in PARTS.values() for k, v in json.loads((OUT / f"teacher_reads_{p['draws']}_{t}.json").read_text()).items()}
def risk(Y, N, s): a = 2 * np.arcsin(np.sqrt((Y + .375) / (Y + N + .75))); return np.where(s > 0, a, np.pi - a)
for t in ("gemma4_1w", "q38_1w"):
    P = ld(t); py, pn = (np.array([P[k][j][:8] for k in keys]) for j in (0, 1)); I = json.loads((OUT / f"teacher_reads_indck_{t}.json").read_text()); cy, cn = (np.array([I[k][j][:1] for k in keys]) for j in (0, 1))
    pr = lambda a, b: (lambda z: z / z.sum(-1, keepdims=True))(np.stack([a, b, np.clip(1 - a - b, 0, 1)], -1)); A, B = pr(py, pn), pr(cy, cn); n1 = (1, 2, 4, 8, 16, 32)  # noqa: E731
    ver = {n: [] for n in n1}; chk = {n: [] for n in n1}; eig = {8 * n: [] for n in (1, 2, 4)}; df = {8 * n: [] for n in (1, 2, 4)}; bs = {8 * n: [] for n in (1, 2, 4)}
    for r in range(20):
        for n in n1:
            c = rng.multinomial(n, A[:, 0]); v = risk(c[:, 0], c[:, 1], sg[0]); ver[n].append(fast_wauc(y, v, tm)); c = rng.multinomial(n, B[:, 0]); chk[n].append(fast_wauc(y, risk(c[:, 0], c[:, 1], sg[0]), tm))
        for n in (1, 2, 4):
            c = rng.multinomial(n, A); g = risk(c[..., 0], c[..., 1], sg).mean(1); eig[8 * n].append(fast_wauc(y, g, tm)); df[8 * n].append(eig[8 * n][-1] - ver[32][-1])
            for _ in range(25): i = np.concatenate([ix[f] for f in rng.choice(F, len(F))]); bs[8 * n].append(fast_wauc(y, g, tm, i) - fast_wauc(y, v, tm, i))
    f = lambda d: {str(k): float(np.mean(v)) for k, v in d.items()}; cv["teachers"][t].update(verdict=f(ver), eight=f(eig), checklist=f(chk), draws="independent")  # noqa: E731
    cv["comparison"][t] = {f"eight at {n} - verdict at 32": [float(np.mean(df[n])), *[float(x) for x in np.percentile(bs[n], [2.5, 97.5])]] for n in df}; print(t, json.dumps(cv["teachers"][t]), cv["comparison"][t], flush=True)
json.dump(cv, open("/home/arya/geodistill/results/geo_curve_ind.json", "w"), indent=1)
