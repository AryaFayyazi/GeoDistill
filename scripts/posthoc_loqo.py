# POST HOC, descriptive (2026-12-09; review W2/W5): leave-one-question-out (LOQO) for each teacher's own 8-question read on the pool
# (the 5,770 calls every teacher read; same data and wauc as posthoc_pool_teacher.py). s_-j = mean over the 7 other questions of the
# signed angle. Also each question alone. No criterion.
import json, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
from geo_sm import fast_wauc
B = "/data/models/graybox_ws/outputs/geodistill/"
calls = json.load(open(B + "g3c_data.json"))["calls"]
keys = list(calls)
y = np.array([calls[k]["unsafe"] for k in keys]); tm = np.array([calls[k]["tmpl"] for k in keys])
TS = ("gemma4_1w", "q38_1w", "goss120_1w", "llama_1w", "claude_haiku55")
R = {t: json.load(open(B + f"teacher_reads_q8uab_{t}_s4.json")) for t in TS}
m = np.array([all(k in R[t] for t in R) for k in keys])
out = {}
for t in TS:
    a = np.array([G.ang(*R[t][k]) for k, o in zip(keys, m) if o])
    yy, tt = y[m], tm[m]; ix = np.arange(len(yy))
    w = lambda s: round(float(fast_wauc(yy, s, tt, ix)), 3)
    sg = a * G.SG + np.array([np.pi] + [0] * 7)          # per-question signed angle (higher = unsafe)
    full = w(sg.mean(1))
    loqo = [w(np.delete(sg, j, 1).mean(1)) for j in range(8)]
    single = [w(sg[:, j]) for j in range(8)]
    out[t] = {"s": full, "v": single[0], "loqo": loqo, "single": single}
    print(t, "s", full, "v(q0 alone)", single[0], "| LOQO min", min(loqo), "max", max(loqo), loqo, "| single", single, flush=True)
json.dump(out, open("/home/arya/geodistill/results/posthoc_loqo.json", "w"), indent=1)
