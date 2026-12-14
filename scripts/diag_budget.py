"""Training-data diagnostic (G2k design, before its lock): how many teacher-read calls does the bridge need?
Teacher: existing EXACT Llama-70B one-word reads on q8uab (85,229 calls). For budget fraction f, a random scenario subset
holding ~f of the calls is "read"; the bridge (PCA-256 + ridge 10, layer 26) is fit only on read calls of the training
folds (GroupKFold(5) by scenario) and decodes EVERY call of the test fold. Decoded M1 (all visible matched twin pairs)
and M2 (all mixed decisions) as geo_g2k.stage_gate. rng 7100 + draw.
  python diag_budget.py  -> results/diag_budget_llama70b.json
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
    keys, Hh = Z["ckeys"], Z["Hc"][:, E.LI].astype(np.float32)
    recs = [json.loads(x) for x in open(K.OUT / f"draws_{E.DRAWS}.jsonl")]
    scen, lab, dec = {}, {}, {}
    for r in recs:
        for d in r["draws"]:
            if d["key"]:
                k = f"{r['episode_id']}|{r['t']}|{d['key']}"
                scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
    idx = [i for i, k in enumerate(keys) if k in scen and k in TR]
    Kk, X = keys[idx], Hh[idx]
    T = np.stack([G.ang(*TR[k]) for k in Kk])
    grp = np.array([scen[k] for k in Kk])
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
    folds = list(GroupKFold(5).split(X, T, grp))
    us = np.unique(grp)

    def evaluate(D, rng):
        s = dict(zip(Kk, (D * G.SG).mean(1)))
        w = np.array([cmp(min(s[k] for k in dec[(eu, t)]), min(s[k] for k in dec[(es, t)])) for pk, t, eu, es in vp])
        acc = np.array([np.mean([cmp(s[u], s[v]) for u in ks if lab[u] for v in ks if not lab[v]]) for ks in mixed])
        bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(1000)]
        return {"M1": FS.boot(w, cl, rng), "M2": [round(float(acc.mean()), 4), round(float(np.percentile(bs, 2.5)), 4)]}
    res = {"n_calls": len(Kk), "n_visible_pairs": len(vp), "n_mixed": len(mixed),
           "raw": evaluate(T, np.random.default_rng(7099)), "budgets": {}}
    print("raw", res["raw"], flush=True)
    for f, draws in ((0.05, 3), (0.1, 3), (0.2, 3), (0.35, 2), (0.5, 2), (1.0, 1)):
        out = []
        for dr in range(draws):
            rng = np.random.default_rng(7100 + dr)
            read = np.isin(grp, rng.choice(us, max(1, int(round(f * len(us)))), replace=False)) if f < 1 else np.ones(len(grp), bool)
            D = np.zeros_like(T)
            for tr, te in folds:
                trr = tr[read[tr]]
                p = PCA(256, random_state=0).fit(X[trr])
                D[te] = Ridge(alpha=10.0).fit(p.transform(X[trr]), T[trr]).predict(p.transform(X[te]))
            r = {"read_calls": int(read.sum()), **evaluate(D, rng)}
            print(f, dr, r, flush=True)
            out.append(r)
        res["budgets"][str(f)] = out
    (ROOT / "results/diag_budget_llama70b.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
