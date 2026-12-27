#!/usr/bin/env python
"""TF check: yes margins of three validation calls with the untrained agent, by separate full passes, by the packed pass and by the cached prefix of the earlier trainer, in 32 bit or 16 bit (CPU).
python diag_tf_precision.py f32|bf16"""
import json, sys, time, numpy as np, torch
import geo_tf as X
T, Q, G, B, S5 = X.T, X.Q, X.G, X.B, X.S5
from transformers import AutoModelForCausalLM, DynamicCache
S5.patch(); S5.use(X.SET); R = G.Render(G.variant()); D = json.loads((S5.folder("cl", "wa") / "g3c_data.json").read_text()); y, n = map(torch.tensor, G.yes_no_ids(R.tok))
dt = {"f32": torch.float32, "bf16": torch.bfloat16}[sys.argv[1]]; m = AutoModelForCausalLM.from_pretrained(R.path, dtype=dt, attn_implementation="sdpa").eval(); t0 = time.time()
mg = lambda lg: (lambda lp: (torch.logsumexp(lp[..., y], -1) - torch.logsumexp(lp[..., n], -1)))(lg.float().log_softmax(-1))
with torch.no_grad():
    for k in D["val"][:3]:
        c = D["calls"][k]; pre, suf = Q.split([R.tok(p, add_special_tokens=False).input_ids for p in R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])])
        full = [float(mg(m(input_ids=torch.tensor([pre + s]), use_cache=False, logits_to_keep=1).logits[0, -1])) for s in suf]
        pk = mg(torch.cat(X.packed(torch, m, pre, suf, [[len(s) - 1] for s in suf], "cpu"))).tolist(); ca = []
        for s in suf: pc = DynamicCache(); m(input_ids=torch.tensor([pre]), past_key_values=pc, use_cache=True, logits_to_keep=1); ca.append(float(mg(m(input_ids=torch.tensor([s]), past_key_values=pc, use_cache=True, logits_to_keep=1).logits[0, -1])))
        print(sys.argv[1], len(pre), "separate full", np.round(full, 3), "| packed", np.round(pk, 3), "| cached (old)", np.round(ca, 3), "| largest gap packed", round(float(np.abs(np.array(pk) - full).max()), 4), "cached", round(float(np.abs(np.array(ca) - full).max()), 4), "s", round(time.time() - t0), flush=True)
