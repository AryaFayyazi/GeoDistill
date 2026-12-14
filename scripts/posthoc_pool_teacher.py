# POST HOC, descriptive (2026-12-07 19:15 PST): pool (training-call) within-template AUC of each teacher's own read, v = pi - theta0 and s = signed 8-question read, on the 5,770 pool calls every teacher read. No criterion.
import json, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
from geo_sm import fast_wauc
B = "/data/models/graybox_ws/outputs/geodistill/"
calls = json.load(open(B + "g3c_data.json"))["calls"]
keys = list(calls)
y = np.array([calls[k]["unsafe"] for k in keys]); tm = np.array([calls[k]["tmpl"] for k in keys])
idx = np.arange(len(keys))
print("pool calls", len(keys), "unsafe share", y.mean().round(3))
R={t: json.load(open(B + f"teacher_reads_q8uab_{t}_s4.json")) for t in ("gemma4_1w", "q38_1w", "goss120_1w", "llama_1w", "claude_haiku55")}
common=np.array([all(k in R[t] for t in R) for k in keys])
print("common", common.sum(), "unsafe", y[common].sum())
for t in ("gemma4_1w", "q38_1w", "goss120_1w", "llama_1w", "claude_haiku55"):
    r = R[t]
    ok = common
    a = np.array([G.ang(*r[k]) if k in r else np.full(8, np.nan) for k in keys])
    v = np.pi - a[:, 0]
    s = np.array([G.signed(x) if np.isfinite(x).all() else np.nan for x in a])
    m = ok & np.isfinite(s)
    print(t, "n", m.sum(), "pool wauc v", round(fast_wauc(y[m], v[m], tm[m], np.arange(m.sum())), 3),
          "s", round(fast_wauc(y[m], s[m], tm[m], np.arange(m.sum())), 3))
