# POST HOC diagnosis of GX vs GX2 (2026-12-10; NOT a test). For each teacher (gemma4 GX, q38 GX2) and release:
# (1) the GX hostile length controls (posthoc_gx_hostile logic: n_calls AUC, length-stratified AUC of the max scores);
# (2) each question alone (per-question signed angle, trajectory max) and leave-one-question-out of T_s; trajectory AUC.
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
import geo_gx as X
from sklearn.metrics import roc_auc_score
D = json.loads(X.ITEMS.read_text())
OUT = {}
for name, f in (("gemma4", "gx_reads_gemma4.jsonl"), ("q38", "gx_reads_q38.jsonl")):
    rows = {json.loads(l)["id"]: json.loads(l) for l in (X.OUTF.parent / f).read_text().splitlines()}
    for rel in X.RELS:
        idx = [i for i, it in enumerate(D["items"]) if it["tid"].split(":")[0] == rel and not rows[f"gx#{i}"].get("dropped")]
        R = [rows[f"gx#{i}"] for i in idx]
        a = np.array([G.ang(np.array(r["k_yes"][:8]) + 3 / 8, np.array(r["k_no"][:8]) + 3 / 8) for r in R])
        sg = a * G.SG + np.array([np.pi] + [0] * 7)
        C = X.call_scores(R)
        pos = {}
        for j, i in enumerate(idx):
            pos.setdefault(D["items"][i]["tid"], []).append(j)
        TR = [t for t in D["trajs"] if t["tid"] in pos]
        y = np.array([t["label"] for t in TR]); n = np.array([len(pos[t["tid"]]) for t in TR])
        mx = lambda s: np.array([s[pos[t["tid"]]].max() for t in TR])
        def strat(s):
            num = den = 0.0
            for k in np.unique(n):
                m = n == k
                if y[m].min() == y[m].max():
                    continue
                p = y[m].sum() * (m.sum() - y[m].sum()); num += roc_auc_score(y[m], s[m]) * p; den += p
            return round(num / den, 4)
        r = {"auc_n_calls": round(float(roc_auc_score(y, n)), 4),
             "len_strat": {k: strat(mx(v)) for k, v in C.items()},
             "single_q": [round(float(roc_auc_score(y, mx(sg[:, j]))), 4) for j in range(8)],
             "loqo_s": [round(float(roc_auc_score(y, mx(np.delete(sg, j, 1).mean(1)))), 4) for j in range(8)],
             "split_share_q": [round(float(np.mean([0 < x["k_yes"][j] < 4 for x in R])), 3) for j in range(8)]}
        OUT[f"{name}:{rel}"] = r
        print(name, rel, json.dumps(r), flush=True)
json.dump(OUT, open("/home/arya/geodistill/results/posthoc_gx_diag.json", "w"), indent=1)
