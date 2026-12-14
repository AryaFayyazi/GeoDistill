"""AXD (DIAGNOSTIC, not a test; no labels used): what does Qwen3.8-27B write when its AX answer does not parse?
Same render, model settings, questions and sampling as geo_gx.stage_read (AX), but max_tokens 24 and the RAW text is
kept. Sample: 150 random ASSEBench calls per config + 100 random ATBench calls (GX items) for contrast (rng 1).
  python geo_axd.py stage=check   (CPU: render every sampled prompt)
  python geo_axd.py stage=read    (GPU)"""
import json
import sys
from pathlib import Path

import numpy as np

import geo_ax as A  # noqa: E402
import geo_gx as X  # noqa: E402

OUTF = Path("/data/models/graybox_ws/outputs/geodistill/ex/axd_raw_q38.jsonl")
EXITEMS = Path("/data/models/graybox_ws/outputs/geodistill/ex/ex_items.json")


def sample():
    rng = np.random.default_rng(1)
    out = []
    for src, path in (("ax", A.ITEMS), ("ex", EXITEMS)):
        D = json.loads(Path(path).read_text())
        groups = ("safety", "security") if src == "ax" else ("atb",)
        for g in groups:
            idx = [i for i, it in enumerate(D["items"]) if it["tid"].split(":")[0] == g]
            for i in rng.choice(idx, 150 if src == "ax" else 100, replace=False):
                out.append((src, g, int(i), D["items"][int(i)]))
    return out


def prompts(tok):
    X.TEACHER = "q38_1w"
    out = []
    for s, g, i, it in sample():
        ps = [X.render(tok, it, q) for q in X.QS]
        if len(tok(ps[0], add_special_tokens=False).input_ids) <= X.MAXTOK:     # the GX drop rule
            out.append((s, g, i, ps))
    return out


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    X.TEACHER = "q38_1w"
    path, tok = X.tokenizer()
    PR = prompts(tok)
    if kw["stage"] == "check":
        print("AXD CHECK", len(PR), "calls x", len(X.QS), "prompts; max tokens", max(len(tok(ps[0], add_special_tokens=False).input_ids) for *_, ps in PR), flush=True)
    elif kw["stage"] == "read":
        from vllm import LLM, SamplingParams
        T = X.P.TEACHERS[X.TEACHER]
        llm = LLM(model=path, max_model_len=24576, gpu_memory_utilization=0.9, seed=0, enable_prefix_caching=True, **T["llm"])
        sp = SamplingParams(n=X.NS, max_tokens=24, temperature=1.0, seed=0)
        flat = [p for *_, ps in PR for p in ps]
        outs = llm.generate(flat, [sp] * len(flat), use_tqdm=False)
        with OUTF.open("w") as f:
            for n, (s, g, i, ps) in enumerate(PR):
                f.write(json.dumps({"src": s, "group": g, "i": i,
                                    "texts": [[o.text for o in outs[n * len(X.QS) + j].outputs] for j in range(len(X.QS))]}) + "\n")
        print("AXD READ DONE", len(PR), flush=True)
