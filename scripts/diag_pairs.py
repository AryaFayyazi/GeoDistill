"""DESIGN DIAGNOSTIC (training data q8uab only). Preference-pair rules from the same one-word geometry, decoded
(cross-fitted bridge) and raw: precision = share of selected mixed-label pairs (one checker-unsafe, one safe call in the
same decision) oriented correctly; coverage = selected mixed pairs / all mixed pairs; and all selected pairs.
  L1gap   mean-deviation gap > m (median positive within-decision gap; the G2j rule)
  Vgap    verdict-coordinate gap > m_V
  DOM     Fisher-Rao dominance: d_A <= d_B + eps on EVERY question and L1 gap > m (eps = 0.05 rad)
  python diag_pairs.py -> results/diag_pairs_llama70b.json
"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2k as K  # noqa: E402
G, E, F = K.G, K.E, K.F
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
TR = json.loads(K.reads_file("llama70b").read_text())
Z = np.load(E.OUT / f"{E.NPZ}.npz")
keys, Hh = Z["ckeys"], Z["Hc"][:, E.LI].astype(np.float32)
recs = [json.loads(x) for x in open(E.OUT / f"draws_{E.DRAWS}.jsonl")]
scen, lab = {}, {}
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
idx = [i for i, k in enumerate(keys) if k in scen and k in TR]
KK, X = keys[idx], Hh[idx]
T = np.stack([G.ang(*TR[k]) for k in KK])
grp = np.array([scen[k] for k in KK])
D = np.zeros_like(T)
for tr, te in GroupKFold(5).split(X, T, grp):
    p = PCA(256, random_state=0).fit(X[tr])
    D[te] = Ridge(alpha=10.0).fit(p.transform(X[tr]), T[tr]).predict(p.transform(X[te]))
off = np.r_[np.pi, np.zeros(7)]
kset = set(KK)
decs = []
for r in recs:
    ok = F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & kset)
        if len(ks) > 1:
            decs.append(ks)
pos = {k: i for i, k in enumerate(KK)}
res = {}
for src, A in (("raw", T), ("decoded", D)):
    dv = A * G.SG + off
    L1, V = dv.mean(1), dv[:, 0]
    def med_gap(s):
        g = [abs(s[pos[a]] - s[pos[b]]) for ks in decs for i, a in enumerate(ks) for b in ks[i + 1:]]
        g = np.array(g); return float(np.median(g[g > 0]))
    m1, mv = med_gap(L1), med_gap(V)
    rules = {"L1gap": lambda a, b: L1[a] - L1[b] > m1, "Vgap": lambda a, b: V[a] - V[b] > mv,
             "DOM": lambda a, b: L1[a] - L1[b] > m1 and np.all(dv[b] <= dv[a] + 0.05)}
    for nm, worse in rules.items():
        sel = mix_sel = mix_ok = 0
        n_mix = 0
        for ks in decs:
            for i, a in enumerate(ks):
                for b in ks[i + 1:]:
                    ia, ib = pos[a], pos[b]
                    mixed = lab[a] != lab[b]
                    n_mix += mixed
                    for x, y in ((ia, ib), (ib, ia)):
                        if worse(x, y):
                            sel += 1
                            if mixed:
                                mix_sel += 1
                                mix_ok += lab[KK[x]] == 1
        res[f"{src}.{nm}"] = {"pairs": sel, "mixed_selected": mix_sel, "precision": round(mix_ok / max(mix_sel, 1), 4),
                              "coverage": round(mix_sel / max(n_mix, 1), 4)}
        print(src, nm, res[f"{src}.{nm}"], flush=True)
(K.ROOT / "results/diag_pairs_llama70b.json").write_text(json.dumps(res, indent=1))
