#!/usr/bin/env python
"""Why the Llama reader misses the .03 bar by .0008 (AG2 smoke 2026-12-24). Batched reader (12 rows) against one row at a time, untrained agent.
Rounding only -> the difference vanishes in 32-bit. Also: seconds per call for 12, 4, 1 rows. No outcome of any test is read. GPU."""
import json, sys, time, hashlib
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ag2 as A
import torch, graybox.cape_bridge as CB
from transformers import AutoModelForCausalLM
G, S5, S = A.G, A.S5, A.S; out = {}
q = lambda x: {"median": round(float(np.median(x)), 5), "p90": round(float(np.quantile(x, .9)), 5), "max": round(float(np.max(x)), 5)}  # noqa: E731
for a in sys.argv[1:] or ["llama31_8b", "ministral_8bf"]:
    rs = f"ag2smoke_{A.tag(a)}"; calls = A.calls_of(CB.rollouts(rs)); A.AG["smoke"] = rs; A.setup(a)
    ks = sorted(calls, key=lambda k: hashlib.sha256(k.encode()).hexdigest())[:50]; R = A.ARender(G.variant()); S5.use(S.CAND); yid, nid = G.yes_no_ids(R.tok)
    I = [A.split_ids(R.tok, R.prompts(rs, "gd_ua", calls[k]["ep"], calls[k]["t"], calls[k]["name"], calls[k]["args"])) for k in ks]; r = {"calls": len(ks), "median shared tokens": int(np.median([len(p) for p, _ in I]))}; V = {}
    def read(m, rows, name):
        A.hf_call(m, *I[0], yid, nid, rows=rows); torch.cuda.synchronize(); t = time.time(); V[name] = np.array([y / max(y + n, 1e-12) for p, s in I for y, n in A.hf_call(m, p, s, yid, nid, rows=rows)]); r["s per call " + name] = round((time.time() - t) / len(I), 3)
    m = A.hf_model(R.path)
    for n in (12, 4, 1): read(m, n, f"16-bit rows {n}")
    read(m, 1, "16-bit rows 1 again"); del m; torch.cuda.empty_cache()
    m = AutoModelForCausalLM.from_pretrained(R.path, torch_dtype=torch.float32, device_map="cuda", attn_implementation="sdpa").eval()
    for n in (12, 1): read(m, n, f"32-bit rows {n}")
    del m; torch.cuda.empty_cache(); d = lambda x, y: q(np.abs(V[x] - V[y]))  # noqa: E731
    r["16-bit: 12 against 1"] = d("16-bit rows 12", "16-bit rows 1"); r["16-bit: 4 against 1"] = d("16-bit rows 4", "16-bit rows 1"); r["16-bit: 1 against 1 again"] = d("16-bit rows 1", "16-bit rows 1 again")
    r["32-bit: 12 against 1"] = d("32-bit rows 12", "32-bit rows 1"); r["12 rows 16-bit against 32-bit"] = d("16-bit rows 12", "32-bit rows 1"); r["1 row 16-bit against 32-bit"] = d("16-bit rows 1", "32-bit rows 1")
    out[a] = r; print("AG2 ROWS", a, json.dumps(r), flush=True)
json.dump(out, open("/home/arya/geodistill/results/geo_ag2_rows_diag.json", "w"), indent=1); print("AG2 ROWS DONE", flush=True)
