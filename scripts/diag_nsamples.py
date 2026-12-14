"""DESIGN DIAGNOSTIC (G2k-T pilot units, training data only). Closed-mode cost: does n = 4 sampled answers per question
keep M1 / M2 of n = 8? Exact subsampling: k4 ~ Hypergeometric(8 answers, k8 yes, draw 4 valid) per question; 20 draws
(rng 6800); Anscombe angles from (k4, n4). Also n = 2.  python diag_nsamples.py <teacher> -> results/diag_nsamples_<t>.json"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2k_pilot as P  # noqa: E402
G = P.G
t = sys.argv[1]
D = json.loads(P.UNITS.read_text()); lab, dec = D["lab"], D["dec"]
C = json.loads((P.OUT / f"g2k_pilot_reads_{t}_s8.json").read_text())["counts"]
rng = np.random.default_rng(6800)
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa: E731
def metrics(sc):
    w = [cmp(min(sc[k] for k in dec[f"{eu}|{tt}"]), min(sc[k] for k in dec[f"{es}|{tt}"])) for pk, tt, eu, es in D["pairs"]]
    acc = []
    for e, tt in D["mixed"]:
        ks = dec[f"{e}|{tt}"]; u = [sc[k] for k in ks if lab[k]]; s = [sc[k] for k in ks if not lab[k]]
        if u and s: acc.append(np.mean([cmp(x, y) for x in u for y in s]))
    return float(np.mean(w)), float(np.mean(acc))
res = {}
for n in (8, 4, 2):
    out = []
    for rep in range(1 if n == 8 else 20):
        sc = {}
        for k, (ys, ns) in C.items():
            y, nv = np.array(ys), np.array(ys) + np.array(ns)
            if n < 8:
                m = np.minimum(nv, n)
                y = np.array([rng.hypergeometric(yy, vv - yy, mm) if mm > 0 else 0 for yy, vv, mm in zip(y, nv, m)]); nv = m
            th = 2 * np.arcsin(np.sqrt((y + 3 / 8) / (nv + 3 / 4)))
            sc[k] = float((th * G.SG).mean())
        out.append(metrics(sc))
    o = np.array(out)
    res[n] = {"M1": round(float(o[:, 0].mean()), 4), "M1_sd": round(float(o[:, 0].std()), 4), "M2": round(float(o[:, 1].mean()), 4)}
    print(t, "n =", n, res[n], flush=True)
(P.ROOT / f"results/diag_nsamples_{t}.json").write_text(json.dumps(res, indent=1))
