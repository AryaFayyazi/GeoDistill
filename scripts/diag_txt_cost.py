# Token cost of the S5D text baselines vs GeoOPD (teacher output tokens per call; student generated tokens per guarded call). Training calls only.
import json, sys, numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_s5d as Z
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
print("MAXGEN", Z.B.MAXGEN)
for tt in ("gm", "qw"):
    T = json.loads(Z.tfile(tt).read_text()); ks = list(T)[:600]; per_text = []; per_call = []
    for k in ks:
        x = T[k]; L = [len(tok(a).input_ids) for q in x["a"] for a in q if a]; per_text += L; per_call.append(sum(L))
    print(tt, "calls", len(T), "teacher texts per call", round(len(per_text) / len(ks), 1), "tokens per text", round(float(np.mean(per_text)), 1), "teacher output tokens per call", round(float(np.mean(per_call)), 1))
