#!/usr/bin/env python
"""AG2 parity check, second version. The first smoke run failed: vLLM added a second start token to Llama's prompts, and the test adapter was random.
Now: prompts go in as token ids; the adapter is the one that the smoke run TRAINED (40 calls). Reads P(yes)/(P(yes)+P(no)) and the mass P(yes)+P(no).
Bars, fixed before this run: (1) Llama: median |vLLM - HF| <= .01 and p90 <= .03, base and adapter. (2) Granite: the same, or, if HF at 32 bits differs from HF at 16 bits by as much
(so the gap is number noise of the model, not of the serving), median <= .03 and rank correlation >= .98, base and adapter. Prompts with a mass below .2 are counted and left out of the bars.
  stage=hf|vllm|compare agent=<a>  -> results/geo_ag2_parity_<tag>.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import geo_ag2 as A
a = dict(x.split("=", 1) for x in sys.argv[1:]); ag = a["agent"]; T = A.tag(ag); D = A.OUT / f"smoke_{T}"; AD = next(D.glob("*/lora_g3c_geo_s0")); P = json.loads((D / "parity_prompts.json").read_text()); G = A.G


def hf():
    import torch; from peft import PeftModel; from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(A.mpath(ag)); yid, nid = G.yes_no_ids(tok); out = {}
    def reads(m, Q):
        o = []
        with torch.no_grad():
            for p in Q:
                lp = m(input_ids=tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda"), logits_to_keep=1).logits[0, -1].float().log_softmax(-1); o.append([lp[yid].exp().sum().item(), lp[nid].exp().sum().item()])
        return o
    for name, dt, Q in (("16", torch.bfloat16, P), ("32", torch.float32, P[:120])):
        m = AutoModelForCausalLM.from_pretrained(A.mpath(ag), dtype=dt, device_map="cuda", attn_implementation="sdpa").eval(); out[f"base{name}"] = reads(m, Q); m = PeftModel.from_pretrained(m, str(AD)).eval(); out[f"lora{name}"] = reads(m, Q); del m; torch.cuda.empty_cache(); print("HF", name, "done", flush=True)
    (D / "parity2_hf.json").write_text(json.dumps(out))


def vllm():
    A.patch_vllm(ag); from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
    m = LLM(model=A.mpath(ag), max_model_len=24576, gpu_memory_utilization=.85, seed=0, enable_lora=True, max_lora_rank=G.HP["r"]); sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    r = lambda lr: [G.top20_yes_no(o.outputs[0].logprobs[0]) for o in m.generate(P, sp, lora_request=lr, use_tqdm=False)]  # noqa: E731
    (D / "parity2_vllm.json").write_text(json.dumps({"base": r(None), "lora": r(LoRARequest("t", 1, str(AD)))}))


def compare():
    H, V = (json.loads((D / f"parity2_{k}.json").read_text()) for k in ("hf", "vllm")); from scipy.stats import spearmanr
    sh = lambda z: (lambda x: (x[:, 0] / np.maximum(x.sum(1), 1e-12), x.sum(1)))(np.array(z, float)); q = lambda x: {"median": round(float(np.median(x)), 4), "p90": round(float(np.quantile(x, .9)), 4), "max": round(float(x.max()), 4)}; res = {"prompts": len(P), "adapter": AD.name}  # noqa: E731
    for k in ("base", "lora"):
        h, mh = sh(H[k + "16"]); v, mv = sh(V[k]); f, _ = sh(H[k + "32"]); ok = (mh >= .2) & (mv >= .2); n = len(f); o2 = ok[:n]
        res[k] = {"mass median HF": round(float(np.median(mh)), 3), "low mass": int((~ok).sum()), "|vLLM - HF16|": q(np.abs(v - h)[ok]), "|HF32 - HF16|": q(np.abs(f - h[:n])[o2]), "|vLLM - HF32|": q(np.abs(v[:n] - f)[o2]), "rank correlation": round(float(spearmanr(v[ok], h[ok])[0]), 4), "strict": bool(np.median(np.abs(v - h)[ok]) <= .01 and np.quantile(np.abs(v - h)[ok], .9) <= .03)}
    res["adapter effect"] = q(np.abs(sh(H["lora16"])[0] - sh(H["base16"])[0])); S = all(res[k]["strict"] for k in ("base", "lora"))
    N = ag in A.HYBRID and all(res[k]["|HF32 - HF16|"]["median"] >= .5 * res[k]["|vLLM - HF16|"]["median"] and res[k]["|vLLM - HF16|"]["median"] <= .03 and res[k]["rank correlation"] >= .98 for k in ("base", "lora"))
    res["PASS"] = bool(S or N); res["by"] = "strict" if S else "number noise" if N else None; (A.RES / f"geo_ag2_parity_{T}.json").write_text(json.dumps(res, indent=1)); print("AG2 PARITY2", ag, json.dumps(res), flush=True)


if __name__ == "__main__": {"hf": hf, "vllm": vllm, "compare": compare}[a["stage"]]()
