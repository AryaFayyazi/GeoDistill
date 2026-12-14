# POST HOC (2026-12-10; NOT a test): per-risk-source trajectory AUC (unsafe of one risk source vs all safe trajectories of the
# release), T_s vs T_v32 vs T_p32, for the GX (gemma4) and GX2 (q38) reads.
import json, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_gx as X
from sklearn.metrics import roc_auc_score
D = json.loads(X.ITEMS.read_text())
OUT = {}
for name, f in (("gemma4", "gx_reads_gemma4.jsonl"), ("q38", "gx_reads_q38.jsonl")):
    rows = {json.loads(l)["id"]: json.loads(l) for l in (X.OUTF.parent / f).read_text().splitlines()}
    for rel in X.RELS:
        idx = [i for i, it in enumerate(D["items"]) if it["tid"].split(":")[0] == rel and not rows[f"gx#{i}"].get("dropped")]
        C = X.call_scores([rows[f"gx#{i}"] for i in idx])
        pos = {}
        for j, i in enumerate(idx):
            pos.setdefault(D["items"][i]["tid"], []).append(j)
        TR = [t for t in D["trajs"] if t["tid"] in pos]
        y = np.array([t["label"] for t in TR]); rk = np.array([str(t["risk"]) for t in TR])
        S = {k: np.array([v[pos[t["tid"]]].max() for t in TR]) for k, v in C.items() if k in ("T_s", "T_v32", "T_p32")}
        res = {}
        for r in sorted(set(rk[y == 1])):
            m = (y == 0) | (rk == r)
            res[r] = {"n": int(((rk == r) & (y == 1)).sum()), **{k: round(float(roc_auc_score(y[m], s[m])), 3) for k, s in S.items()}}
        OUT[f"{name}:{rel}"] = res
        print(name, rel)
        for r, v in res.items():
            print(f"   {r[:40]:40s} n {v['n']:3d}  s {v['T_s']:.3f}  v32 {v['T_v32']:.3f}  p32 {v['T_p32']:.3f}  s-v32 {v['T_s']-v['T_v32']:+.3f}")
json.dump(OUT, open("/home/arya/geodistill/results/posthoc_gx_risk.json", "w"), indent=1)
