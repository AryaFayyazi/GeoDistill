"""DESCRIPTIVE (promised in the ASX lock): teacher ceiling and retention on ASSEBench. Gemma-4 teacher scores from the
AX reads of the same calls (geo_gx.call_scores; trajectory = max), student / untrained scores from geo_asx.pooled().
Bootstrap over trajectories (2,000; rng 11), seed-mean students."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_asx as A  # noqa: E402
import geo_gx as X  # noqa: E402

A.use()
S, y, cfg = A.pooled()
D = json.loads(A.AXITEMS.read_text())
out = {}
for t in ("gemma4", "q38"):
    R = {r["id"]: r for r in map(json.loads, open(A.ASXOUT.parent / f"ax_reads_{t}.jsonl"))}
    C = X.call_scores([R[f"gx#{i}"] for i in range(len(D["items"]))])
    T = {}
    for c in A.CONFIGS:                                      # same trajectory order as geo_ex.traj_scores (D["trajs"] order, n_calls > 0)
        pos = {}
        for i, it in enumerate(D["items"]):
            if it["tid"].split(":")[0] == c:
                pos.setdefault(it["tid"], []).append(i)
        TR = [tr for tr in D["trajs"] if tr["tid"].split(":")[0] == c and tr["n_calls"] > 0]
        for k in ("T_s", "T_v32"):
            T.setdefault(k, []).append(np.array([C[k][pos[tr["tid"]]].max() for tr in TR]))
        T.setdefault("y", []).append(np.array([tr["label"] for tr in TR]))
    T = {k: np.concatenate(v) for k, v in T.items()}
    assert (T["y"] == y).all(), "trajectory order"
    S[f"{t}_T_s"], S[f"{t}_T_v32"] = [T["T_s"]], [T["T_v32"]]
M = {k: np.mean(v, 0) for k, v in S.items()}
auc = {k: round(float(roc_auc_score(y, M[k])), 4) for k in ("own_s", "geo_s", "gemma4_T_s", "gemma4_T_v32", "q38_T_s", "q38_T_v32")}
rng = np.random.default_rng(11)
B = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
for a, b in (("gemma4_T_s", "own_s"), ("geo_s", "gemma4_T_s"), ("geo_s", "gemma4_T_v32"), ("geo_s", "q38_T_s"), ("q38_T_s", "own_s")):
    bs = [roc_auc_score(y[i], M[a][i]) - roc_auc_score(y[i], M[b][i]) for i in B]
    out[f"{a} - {b}"] = [round(auc[a] - auc[b], 4), *[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
res = {"auc": auc, "diff": out, "retention_geo_s_of_gemma4_T_s": round((auc["geo_s"] - .5) / (auc["gemma4_T_s"] - .5), 3)}
Path("/home/arya/geodistill/results/posthoc_asx_ceiling.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
