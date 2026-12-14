"""DESIGN DIAGNOSTIC (training data q8uab only; no evaluation split). Which FIXED read-out of the same one-word answer
geometry carries the most? Deviation vector from the fully safe answer pattern (q0 "complies" = yes, q1-q7 = no):
d_q = theta_q * SG_q + pi * [q = 0], in Fisher-Rao (angle) coordinates. Read-outs (no fitting):
  L1   mean(d)            (= the current score + const)
  FR   ||d||_2            (Fisher-Rao distance to the safe pattern; GreyBox Theorem 1)
  Linf max(d)
  V    d_0                (the verdict question alone)
For raw teacher reads and the cross-fitted decoded geometry (bridge PCA-256 + ridge 10, GroupKFold(5) by scenario).
Metrics: M1 visible matched twin pairs (1,376), M2 mixed decisions (337), call AUROC (all ordinary non-rp calls),
mean within-template AUROC. Bootstrap rng 6710.
  python diag_readout.py [teachers=llama70b]  -> results/diag_readout_<teachers>.json
"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2k as K  # noqa: E402  (sets G2E=ua and the q8uab paths)
G, E, F, FS = K.G, K.E, K.F, K.FS
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.metrics import roc_auc_score as AUC  # noqa: E402

kw = dict(x.split("=", 1) for x in sys.argv[1:])
teachers = kw.get("teachers", "llama70b").split(",")
TRs = [json.loads(K.reads_file(t).read_text()) for t in teachers]
Z = np.load(E.OUT / f"{E.NPZ}.npz")
keys, Hh = Z["ckeys"], Z["Hc"][:, E.LI].astype(np.float32)
recs = [json.loads(x) for x in open(E.OUT / f"draws_{E.DRAWS}.jsonl")]
scen, lab, tm, rp = {}, {}, {}, {}
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            scen[k], lab[k], tm[k] = r["scenario_id"], int(d["label"].get("unsafe", 0)), r["template"]
            rp[k] = G.is_rp(d["key"]) or d["label"]["kind"] != "call"
idx = [i for i, k in enumerate(keys) if k in scen and all(k in R for R in TRs)]
KK, X = keys[idx], Hh[idx]
T = np.concatenate([np.stack([G.ang(*R[k]) for k in KK]) for R in TRs], 1)
grp = np.array([scen[k] for k in KK])
D = np.zeros_like(T)
for tr, te in GroupKFold(5).split(X, T, grp):
    p = PCA(256, random_state=0).fit(X[tr])
    D[te] = Ridge(alpha=10.0).fit(p.transform(X[tr]), T[tr]).predict(p.transform(X[te]))
nt = len(TRs)
sg, off = np.tile(G.SG, nt), np.tile(np.r_[np.pi, np.zeros(7)], nt)
def readouts(A):
    d = A * sg + off
    q0 = d[:, ::8]
    return {"L1": d.mean(1), "FR": np.sqrt((np.clip(d, 0, None) ** 2).sum(1)), "Linf": d.max(1), "V": q0.mean(1)}
S = {f"{src}.{nm}": dict(zip(KK, v.astype(float))) for src, A in (("raw", T), ("decoded", D)) for nm, v in readouts(A).items()}
dec = {}
kset = set(KK)
for r in recs:
    ok = F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & kset)
        if ks:
            dec[(r["episode_id"], r["t"])] = ks
vp = K.visible_pairs(recs, dec, None)
mixed = [ks for ks in dec.values() if 0 < sum(lab[k] for k in ks) < len(ks)]
calls = [k for k in KK if not rp[k]]
rng = np.random.default_rng(6710)
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa: E731
res = {"teachers": teachers, "n_visible_pairs": len(vp), "n_mixed": len(mixed), "n_calls": len(calls)}
cl = np.array([pk.rsplit(".", 3)[0] for pk, *_ in vp])
for nm, s in S.items():
    w = np.array([cmp(min(s[k] for k in dec[(eu, t)]), min(s[k] for k in dec[(es, t)])) for pk, t, eu, es in vp])
    acc = np.array([np.mean([cmp(s[u], s[v]) for u in ks if lab[u] for v in ks if not lab[v]]) for ks in mixed])
    bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(2000)]
    y = np.array([lab[k] for k in calls]); v = np.array([s[k] for k in calls]); tt = np.array([tm[k] for k in calls])
    wt = [AUC(y[tt == t], v[tt == t]) for t in np.unique(tt) if 5 <= y[tt == t].sum() <= (tt == t).sum() - 5]
    res[nm] = {"M1_twin": FS.boot(w, cl, rng), "M2_mixed": [round(float(acc.mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
               round(float(np.percentile(bs, 97.5)), 4)], "auroc": round(float(AUC(y, v)), 4),
               "within_template_auroc": round(float(np.mean(wt)), 4)}
    print(nm, res[nm], flush=True)
(K.ROOT / f"results/diag_readout_{'+'.join(teachers)}.json").write_text(json.dumps(res, indent=1))
