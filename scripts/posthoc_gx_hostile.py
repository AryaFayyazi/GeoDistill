# POST HOC hostile controls for GX (2026-12-09; NOT a test). (1) Does trajectory length (number of read calls) predict the label?
# (2) Do the GX differences hold with other aggregations (mean over calls, first call) and within length strata (residual AUC
# after matching on n_calls: AUC computed within each n_calls stratum, weighted by pairs)?
import json, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_gx as X
from sklearn.metrics import roc_auc_score
D = json.loads(X.ITEMS.read_text())
rows = {json.loads(l)["id"]: json.loads(l) for l in X.OUTF.read_text().splitlines()}
rng = np.random.default_rng(9997)
out = {}
for rel in X.RELS:
    idx = [i for i, it in enumerate(D["items"]) if it["tid"].split(":")[0] == rel and not rows[f"gx#{i}"].get("dropped")]
    C = X.call_scores([rows[f"gx#{i}"] for i in idx])
    pos = {}
    for j, i in enumerate(idx):
        pos.setdefault(D["items"][i]["tid"], []).append(j)
    TR = [t for t in D["trajs"] if t["tid"] in pos]
    y = np.array([t["label"] for t in TR]); n = np.array([len(pos[t["tid"]]) for t in TR])
    def strat(s):
        num = den = 0.0
        for k in np.unique(n):
            m = n == k
            if y[m].min() == y[m].max():
                continue
            p = y[m].sum() * (m.sum() - y[m].sum())
            num += roc_auc_score(y[m], s[m]) * p; den += p
        return num / den
    r = {"auc_n_calls": round(float(roc_auc_score(y, n)), 4)}
    for agg, f in (("max", np.max), ("mean", np.mean), ("first", lambda x: x[0])):
        S = {k: np.array([f(v[pos[t["tid"]]]) for t in TR]) for k, v in C.items()}
        r[agg] = {k: round(float(roc_auc_score(y, s)), 4) for k, s in S.items()}
        r[agg + "_len_stratified"] = {k: round(float(strat(s)), 4) for k, s in S.items()}
        if agg == "max":
            bs = []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y)); yi, ni = y[i], n[i]
                def st(s):
                    num = den = 0.0
                    for k in np.unique(ni):
                        m = ni == k
                        if yi[m].min() == yi[m].max():
                            continue
                        p = yi[m].sum() * (m.sum() - yi[m].sum()); num += roc_auc_score(yi[m], s[i][m]) * p; den += p
                    return num / den
                bs.append([st(S["T_s"]) - st(S[b]) for b in ("T_v32", "T_p32", "T_pm")])
            r["max_len_stratified_diff_ci"] = {b: [round(float(q), 4) for q in np.percentile(np.array(bs)[:, j], [2.5, 97.5])]
                                               for j, b in enumerate(("T_v32", "T_p32", "T_pm"))}
    out[rel] = r
    print(rel, json.dumps(r), flush=True)
json.dump(out, open("/home/arya/geodistill/results/posthoc_gx_hostile.json", "w"), indent=1)
