# DEV (post hoc on seen data; 2026-12-10): choose a label-free read-out for external data from a FIXED candidate set, by a FIXED rule,
# on the GX + GX2 ATBench reads. Candidates (all use the same 8 x 4 answers; no labels):
#   s   : G.signed (mean of the 8 signed angles)                      (the current read-out)
#   c   : z(v4) + z(s); z = mean, SD over ALL read calls of the release (label-free)
#   pc1 : weights = first principal component of the 8 per-question signed angles over all calls (label-free), sign so that the
#         question-0 weight > 0; score = weighted sum
# Rule: maximise min over (teacher x release) of AUC(candidate) - AUC(T_v32) (trajectory max).
import json, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
import geo_gx as X
from sklearn.metrics import roc_auc_score
D = json.loads(X.ITEMS.read_text())
z = lambda x: (x - x.mean()) / x.std()
out = {}
for name, f in (("gemma4", "gx_reads_gemma4.jsonl"), ("q38", "gx_reads_q38.jsonl")):
    rows = {json.loads(l)["id"]: json.loads(l) for l in (X.OUTF.parent / f).read_text().splitlines()}
    for rel in X.RELS:
        idx = [i for i, it in enumerate(D["items"]) if it["tid"].split(":")[0] == rel and not rows[f"gx#{i}"].get("dropped")]
        R = [rows[f"gx#{i}"] for i in idx]
        C = X.call_scores(R)
        a = np.array([G.ang(np.array(r["k_yes"][:8]) + 3 / 8, np.array(r["k_no"][:8]) + 3 / 8) for r in R])
        sg = a * G.SG + np.array([np.pi] + [0] * 7)
        u, s_, vt = np.linalg.svd(sg - sg.mean(0), full_matrices=False)
        w = vt[0] * np.sign(vt[0][0])
        cand = {"s": C["T_s"], "c": z(C["T_v4"]) + z(C["T_s"]), "pc1": (sg - sg.mean(0)) @ w, "T_v32": C["T_v32"]}
        pos = {}
        for j, i in enumerate(idx):
            pos.setdefault(D["items"][i]["tid"], []).append(j)
        TR = [t for t in D["trajs"] if t["tid"] in pos]
        y = np.array([t["label"] for t in TR])
        auc = {k: round(float(roc_auc_score(y, np.array([v[pos[t["tid"]]].max() for t in TR]))), 4) for k, v in cand.items()}
        out[f"{name}:{rel}"] = {"auc": auc, "pc1_w": [round(float(x), 3) for x in w]}
        print(name, rel, auc, "pc1 w", out[f"{name}:{rel}"]["pc1_w"], flush=True)
m = {k: min(out[c]["auc"][k] - out[c]["auc"]["T_v32"] for c in out) for k in ("s", "c", "pc1")}
out["min_gain_vs_v32"] = {k: round(v, 4) for k, v in m.items()}
out["chosen"] = max(m, key=m.get)
print("min gain vs T_v32", out["min_gain_vs_v32"], "chosen", out["chosen"])
json.dump(out, open("/home/arya/geodistill/results/posthoc_gx_readout_dev.json", "w"), indent=1)
