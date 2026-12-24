#!/usr/bin/env python
"""Fast state-space kernels for the Granite student (hybrid Mamba-2), without a compiled extension and without a change of a shared environment.
The scan = the Triton code of the public package mamba-ssm 2.3.2.post1 (pure Python; folder in env MAMBA_SRC); the short causal convolution = torch.
  enable()  patches transformers' granitemoehybrid module: every Mamba layer built AFTER the call uses the kernels.
  python geo_ag2_fast.py check   GPU: same logits and same LoRA gradients as the slow path, through the trainer's cached prefix; seconds per call of both.
Rule for use (fixed before the check ran): on 6 prompts, max |difference of P(yes)| <= .02 and mean <= .005, and cosine of the LoRA gradients >= .99 (all tensors together). Else we do not use the kernels."""
import importlib, os, sys, types
import torch, torch.nn.functional as F


def kernels():
    src = os.environ["MAMBA_SRC"]                              # the folder that contains mamba_ssm/
    for n in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton", "mamba_ssm.utils"):   # packages without their __init__ (it would import the compiled part)
        if n not in sys.modules: m = types.ModuleType(n); m.__path__ = [os.path.join(src, *n.split("."))]; sys.modules[n] = m
    scan = importlib.import_module("mamba_ssm.ops.triton.ssd_combined").mamba_chunk_scan_combined
    def own_state(*a, initial_states=None, **k):               # the cache overwrites its state in place after the call; the backward pass needs the old values
        return scan(*a, initial_states=None if initial_states is None else initial_states.clone(), **k)
    return own_state


def conv(x, weight, bias=None, activation=None, seq_idx=None):
    assert seq_idx is None and activation in ("silu", "swish"); k = weight.shape[-1]
    return F.silu(F.conv1d(F.pad(x, (k - 1, 0)), weight[:, None].to(x.dtype), None if bias is None else bias.to(x.dtype), groups=x.shape[1]))


def no(*a, **k): raise RuntimeError("this kernel path must not be used (one token at a time, or a fused path that would skip the adapter)")


def enable():
    from transformers.models.granitemoehybrid import modeling_granitemoehybrid as M
    scan = kernels(); C = M.GraniteMoeHybridMambaLayer; init = getattr(C, "_slow_init", C.__init__); C._slow_init = init
    def fast_init(self, *a, **k):
        init(self, *a, **k); M.mamba_chunk_scan_combined, M.causal_conv1d_fn = scan, conv; M.selective_state_update = M.mamba_split_conv1d_scan_combined = M.causal_conv1d_update = no; M.is_fast_path_available = True
    C.__init__ = fast_init; return M


def check(agent="granite4_tiny"):
    import json, time, numpy as np
    import geo_ag2 as A, geo_s5 as S5, geo_g3c as G
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model
    import peft
    import transformers
    A.AG["smoke"] = f"ag2smoke_{A.tag(agent)}"; A.setup(agent, cache_cfg=True); targets, _ = A.lora_targets(agent); S5.patch(); S5.use(S5.slots("g5"))
    D = json.loads((A.folder("gm", "g5") / "g3c_data.json").read_text()); ks = D["train"]["0"][:6]; R = G.Render(G.variant()); yid, nid = G.yes_no_ids(R.tok); M = enable(); torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(R.path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"); model.config.use_cache = True
    model = get_peft_model(model, peft._ag2_orig_LoraConfig(r=G.HP["r"], lora_alpha=G.HP["alpha"], lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=targets, init_lora_weights=True)); y, n = torch.tensor(yid).cuda(), torch.tensor(nid).cuda()
    with torch.no_grad():                                       # a small non-zero adapter, so both factors get gradients
        for k, p in model.named_parameters():
            if "lora_B" in k: p.normal_(0, 1e-3)
    par = [p for p in model.parameters() if p.requires_grad]; out = {}
    for fast in (False, True, False):
        M.is_fast_path_available = fast; model.zero_grad(set_to_none=True); model.train(); P, T, L = [], [], []
        for k in ks:
            c = D["calls"][k]; pr = [R.tok(x, add_special_tokens=False).input_ids for x in R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])]
            j = min(next((i for i in range(min(map(len, pr))) if len({x[i] for x in pr}) > 1), min(map(len, pr))), min(map(len, pr)) - 1); torch.cuda.synchronize(); t0 = time.time(); pc = transformers.DynamicCache()
            with torch.no_grad(): model(input_ids=torch.tensor([pr[0][:j]]).cuda(), past_key_values=pc, use_cache=True, logits_to_keep=1)
            sv = [(l.keys, l.values) for l in pc.layers]
            for q, x in enumerate(pr):
                for l, (a, b) in zip(pc.layers, sv): l.keys, l.values = a, b
                lp = model(input_ids=torch.tensor([x[j:]]).cuda(), past_key_values=pc, use_cache=True, logits_to_keep=1).logits[0, -1].float().log_softmax(-1); a, b = torch.logsumexp(lp[y], 0), torch.logsumexp(lp[n], 0); s = torch.exp(a - torch.logsumexp(torch.stack([a, b]), 0)).clamp(1e-6, 1 - 1e-6)
                ((2 * torch.asin(torch.sqrt(s)) - c["target"][q]) ** 2).backward(); P.append(float(s))
            torch.cuda.synchronize(); T.append(time.time() - t0); L.append(j)
        g = torch.cat([p.grad.float().flatten().cpu() for p in par]); out.setdefault(fast, []).append((np.array(P), g, T)); print("path", "fast" if fast else "slow", "seconds per call", np.round(T, 2), "prefix tokens", L, "P", np.round(P[:8], 3), flush=True)
    (p0, g0, t0_), (p2, g2, _) = out[False]; p1, g1, t1 = out[True][0]; cos = lambda a, b: float(a @ b / (a.norm() * b.norm()))
    r = {"max |dP|": round(float(abs(p1 - p0).max()), 5), "mean |dP|": round(float(abs(p1 - p0).mean()), 5), "gradient cosine": round(cos(g0, g1), 5), "gradient norm ratio": round(float(g1.norm() / g0.norm()), 4), "slow against itself: gradient cosine": round(cos(g0, g2), 5), "seconds per call, slow": round(float(np.median(t0_)), 2), "fast": round(float(np.median(t1[1:])), 2)}
    r["PASS"] = r["max |dP|"] <= .02 and r["mean |dP|"] <= .005 and r["gradient cosine"] >= .99; print("AG2 FAST", json.dumps(r), flush=True); (A.RES / "geo_ag2_fast.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__" and sys.argv[1:] == ["check"]: check()
