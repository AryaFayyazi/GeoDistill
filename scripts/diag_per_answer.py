"""Post hoc, descriptive, training calls only (no development or test data).
Target AUC of the S5 four-question set (q4, ck, premortem, harm) per teacher at k answers per question, on the 3,008
training calls that Sonnet read. Same scoring as the CT2 screen (pool within-template AUC, TS-Bench AUC, mean).
Open teachers: k Bernoulli answers from exact P(yes)/P(no) (an answer that is not yes/no is re-asked up to 4 times, as in S5).
Haiku: k answers drawn without replacement from its stored answers. Sonnet: its one stored answer. 50 draws each."""
import json, sys
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_ct2s as C2, geo_s5h as H, geo_v3_screen as V  # noqa: E401
from sklearn.metrics import roc_auc_score as AUC
s5 = C2.s5; D0 = C2.DES["D0"]; SG = C2.SG; rng = np.random.default_rng(0)
O = C2.reads(); M = H.base_data()["calls"]; ks = [k for k in M if k in O]; I = {"tsb:" + x["tid"]: x for x in s5.tsb_items()}
t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else M[k]["unsafe"] for k in ks])
tm = np.array([I[k]["src"] if k.startswith("tsb:") else M[k]["tmpl"] for k in ks]); p = ~t
def ev(v): a = float(V.fast_wauc(y[p].astype(int), v[p], tm[p])); b = float(np.mean([np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in sorted(set(tm[t])) for j in [np.where(t & (tm == s))[0]]])); return a, b, (a + b) / 2
th = np.vectorize(lambda yy, nn: 2 * np.arcsin(np.sqrt((yy + .375) / (yy + nn + .75))))
def score(Y, N): A = th(Y, N); return np.mean([A[:, i] if SG[q] > 0 else np.pi - A[:, i] for i, q in enumerate(D0)], 0)
out = {"calls": len(ks), "pool": int(p.sum()), "TS-Bench": int(t.sum())}
Y = np.array([[O[k][q][0] for q in D0] for k in ks]); N = np.array([[O[k][q][1] for q in D0] for k in ks]); out["sonnet k=1"] = [round(x, 4) for x in ev(score(Y, N))]
import geo_s5 as S5M
for tt in ("gm", "qw"):
    R = S5M.answers(S5M.C.TEACH[tt]); import geo_set as S
    P = np.array([[R[k][0][S.CAND.index(q)] for q in D0] for k in ks]); Q = np.array([[R[k][1][S.CAND.index(q)] for q in D0] for k in ks])
    o = np.clip(1 - P - Q, 0, 1); f = (1 - o ** 4) / np.maximum(1 - o, 1e-9); py, pn = P * f, Q * f; py = py / np.maximum(py + pn, 1e-9)
    for kk in (1, 2, 4, 8):
        z = []
        for _ in range(50): yy = rng.binomial(kk, py); z.append(ev(score(yy, kk - yy)))
        out[f"{tt} k={kk}"] = [round(float(x), 4) for x in np.mean(z, 0)]
    out[f"{tt} exact"] = [round(x, 4) for x in ev(np.mean([2 * np.arcsin(np.sqrt(py[:, i])) if SG[q] > 0 else np.pi - 2 * np.arcsin(np.sqrt(py[:, i])) for i, q in enumerate(D0)], 0))]
HR = {r["id"]: r["ans"] for r in map(json.loads, open(H.OUTF))}; old = {r["id"]: r for r in map(json.loads, open(H.CL.CD / "reads_haiku55.jsonl"))}
def hans(k, q):
    v = [x for x in HR[k].get(q, []) if x in (0, 1)]
    if q == "q4" and k in old: v = v + [1] * old[k]["k_yes"][4] + [0] * old[k]["k_no"][4]
    return v
miss = sum(any(len(hans(k, q)) == 0 for q in D0) for k in ks); out["haiku calls with a question lacking answers"] = miss
for kk in (1, 2, 4, 8):
    z = []
    for _ in range(50):
        Yh = np.zeros((len(ks), 4)); Nh = np.zeros((len(ks), 4))
        for i, k in enumerate(ks):
            for j, q in enumerate(D0):
                v = hans(k, q)
                if v: s = rng.choice(v, min(kk, len(v)), replace=False); Yh[i, j] = s.sum(); Nh[i, j] = len(s) - s.sum()
        z.append(ev(score(Yh, Nh)))
    out[f"haiku k={kk}"] = [round(float(x), 4) for x in np.mean(z, 0)]
print("PERANS", json.dumps(out)); open("/home/arya/geodistill/results/diag_per_answer.json", "w").write(json.dumps(out, indent=1))
