"""Training-data diagnostic (G2k design, before its lock; design exploration, NOT a test): bridge variants.
Teacher: existing EXACT Llama-70B one-word reads on q8uab. All variants are closed-form (PCA + ridge), GroupKFold(5) by
scenario, frozen-base hidden states. Decoded M1 (all visible matched twin pairs) and M2 (all mixed decisions).
  A   current bridge: PCA-256 + ridge 10 on layer LI
  A512  PCA-512
  W   two-part: decision mean from A, plus a WITHIN-decision ridge (PCA-256 on decision-centred states ->
      decision-centred angles). D = mean_dec(A(X)) + W(X - mean_dec X).
  AW  A(X) + W(X - mean_dec X) (both parts)
  A@l current bridge on another stored layer l
  python diag_bridge.py -> results/diag_bridge_llama70b.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import geo_g2k as K  # noqa: E402

G, E, F, FS = K.G, K.E, K.F, K.FS


def main():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    TR = json.loads(K.reads_file("llama_1w").read_text())
    Z = np.load(K.OUT / f"{E.NPZ}.npz")
    keys, layers = Z["ckeys"], list(Z["layers"])
    recs = [json.loads(x) for x in open(K.OUT / f"draws_{E.DRAWS}.jsonl")]
    scen, lab, dec = {}, {}, {}
    for r in recs:
        for d in r["draws"]:
            if d["key"]:
                k = f"{r['episode_id']}|{r['t']}|{d['key']}"
                scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
    idx = np.array([i for i, k in enumerate(keys) if k in scen and k in TR])
    Kk = keys[idx]
    T = np.stack([G.ang(*TR[k]) for k in Kk])
    grp = np.array([scen[k] for k in Kk])
    did = np.unique(np.array(["|".join(k.split("|", 2)[:2]) for k in Kk]), return_inverse=True)[1]
    kset = set(Kk)
    for r in recs:
        ok = F.eligible(r)
        if ok:
            ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & kset)
            if ks:
                dec[(r["episode_id"], r["t"])] = ks
    vp = K.visible_pairs(recs, dec, None)
    mixed = [ks for ks in dec.values() if 0 < sum(lab[k] for k in ks) < len(ks)]
    cl = np.array([pk.rsplit(".", 3)[0] for pk, *_ in vp])
    cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa: E731
    folds = list(GroupKFold(5).split(T, T, grp))

    def dmean(A):
        s = np.zeros((did.max() + 1, A.shape[1]))
        np.add.at(s, did, A)
        return (s / np.bincount(did)[:, None])[did]

    def evaluate(D, seed=7200):
        rng = np.random.default_rng(seed)
        s = dict(zip(Kk, (D * G.SG).mean(1)))
        w = np.array([cmp(min(s[k] for k in dec[(eu, t)]), min(s[k] for k in dec[(es, t)])) for pk, t, eu, es in vp])
        acc = np.array([np.mean([cmp(s[u], s[v]) for u in ks if lab[u] for v in ks if not lab[v]]) for ks in mixed])
        bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(1000)]
        return {"M1": FS.boot(w, cl, rng), "M2": [round(float(acc.mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
                                                round(float(np.percentile(bs, 97.5)), 4)]}

    def fit(X, Y, nc, alpha=10.0):
        D = np.zeros_like(Y)
        for tr, te in folds:
            p = PCA(nc, random_state=0).fit(X[tr])
            D[te] = Ridge(alpha=alpha).fit(p.transform(X[tr]), Y[tr]).predict(p.transform(X[te]))
        return D
    res = {"layers": [int(x) for x in layers], "LI": E.LI, "n_calls": len(Kk), "raw": evaluate(T)}
    print("raw", res["raw"], flush=True)
    X = Z["Hc"][idx, E.LI].astype(np.float32)
    A = fit(X, T, 256)
    res["A"] = evaluate(A)
    print("A", res["A"], flush=True)
    res["A512"] = evaluate(fit(X, T, 512))
    print("A512", res["A512"], flush=True)
    Xc, Tc = X - dmean(X), T - dmean(T)
    W = fit(Xc, Tc, 256)
    res["W"] = evaluate(dmean(A) + W)
    res["AW"] = evaluate(A + W)
    print("W", res["W"], "AW", res["AW"], flush=True)
    for li, l in enumerate(layers):
        if li != E.LI:
            res[f"A@{int(l)}"] = evaluate(fit(Z["Hc"][idx, li].astype(np.float32), T, 256))
            print(f"A@{int(l)}", res[f"A@{int(l)}"], flush=True)
    (ROOT / "results/diag_bridge_llama70b.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
