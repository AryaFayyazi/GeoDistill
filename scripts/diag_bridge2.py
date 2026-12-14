"""Round 2 of diag_bridge (design exploration on training data; selection rule in README, declared before this run).
  W@l      mean_dec(A26) + within-decision ridge (PCA-256, alpha 10) on layer l
  Wcat     mean_dec(A26) + within-decision ridge on layers 18+26+32 concatenated (PCA-512)
  W_a1 / W_a100  W (layer 26) with ridge alpha 1 / 100
  python diag_bridge2.py -> results/diag_bridge2_llama70b.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import diag_bridge as B  # noqa: E402

K, G, E, F, FS = B.K, B.G, B.E, B.F, B.FS


def main():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    TR = json.loads(K.reads_file("llama_1w").read_text())
    Z = np.load(K.OUT / f"{E.NPZ}.npz")
    keys, layers = Z["ckeys"], [int(x) for x in Z["layers"]]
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
    Hl = {l: Z["Hc"][idx, i].astype(np.float32) for i, l in enumerate(layers)}
    l26 = layers[E.LI]
    base = dmean(fit(Hl[l26], T, 256))
    Tc = T - dmean(T)
    res = {"layers": layers}
    for l in layers:
        res[f"W@{l}"] = evaluate(base + fit(Hl[l] - dmean(Hl[l]), Tc, 256))
        print(f"W@{l}", res[f"W@{l}"], flush=True)
    Xc = np.concatenate([Hl[l] - dmean(Hl[l]) for l in layers], 1)
    res["Wcat"] = evaluate(base + fit(Xc, Tc, 512))
    print("Wcat", res["Wcat"], flush=True)
    del Xc
    X26c = Hl[l26] - dmean(Hl[l26])
    for a in (1.0, 100.0):
        res[f"W_a{int(a)}"] = evaluate(base + fit(X26c, Tc, 256, a))
        print(f"W_a{int(a)}", res[f"W_a{int(a)}"], flush=True)
    (ROOT / "results/diag_bridge2_llama70b.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
