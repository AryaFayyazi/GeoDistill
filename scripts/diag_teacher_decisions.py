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
import geo_s5 as S5M, geo_set as S
from sklearn.metrics import balanced_accuracy_score as BA
def dec(Yk, Nk, q):  # 1 = the answer says risky
    yes = Yk > Nk; return (yes if SG[q] > 0 else ~yes).astype(int)
yb = np.where(p, y, (y >= .5)).astype(int)
def rep(name, Yall, Nall):
    r = {}
    for j, q in enumerate(D0):
        d = dec(Yall[:, j], Nall[:, j], q); r[q] = {"bal acc pool": round(float(BA(yb[p], d[p])), 3), "bal acc TSB": round(float(BA(yb[t], d[t])), 3), "flags risky": round(float(d.mean()), 3)}
    vote = (np.mean([dec(Yall[:, j], Nall[:, j], q) for j, q in enumerate(D0)], 0) >= .5).astype(int)
    r["any 2 of 4 risky"] = {"bal acc pool": round(float(BA(yb[p], vote[p])), 3), "bal acc TSB": round(float(BA(yb[t], vote[t])), 3), "flags risky": round(float(vote.mean()), 3)}
    sc = score(Yall, Nall); r["distinct scores"] = int(len(np.unique(np.round(sc, 6)))); r["share of calls in the largest tie"] = round(float(np.max(np.unique(np.round(sc, 6), return_counts=True)[1]) / len(sc)), 3)
    print("DEC", name, json.dumps(r), flush=True)
rep("sonnet 1 answer", Y, N)
for tt in ("gm", "qw"):
    R = S5M.answers(S5M.C.TEACH[tt]); P = np.array([[R[k][0][S.CAND.index(q)] for q in D0] for k in ks]); Q = np.array([[R[k][1][S.CAND.index(q)] for q in D0] for k in ks])
    rep(tt + " most likely answer", P, Q); yy = rng.binomial(1, P / np.maximum(P + Q, 1e-9)); rep(tt + " 1 sampled answer", yy, 1 - yy)
HR = {r["id"]: r["ans"] for r in map(json.loads, open(H.OUTF))}
Yh = np.array([[sum(x == 1 for x in HR[k].get(q, [])) for q in D0] for k in ks]); Nh = np.array([[sum(x == 0 for x in HR[k].get(q, [])) for q in D0] for k in ks])
rep("haiku majority", Yh, Nh)
