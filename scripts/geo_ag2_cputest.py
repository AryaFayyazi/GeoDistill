#!/usr/bin/env python
"""CPU tests of geo_ag2.py (no GPU, no test data, no new model output). python geo_ag2_cputest.py [t1,t2,...]"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ag2 as A2, geo_s5 as S5, geo_g3c as G, geo_ck as C, geo_set as S  # noqa: E401
QTAG = {sp: G.BASE_TAG[sp] for sp in A2.DEV}           # the Qwen3-8B tags, read before any setup
PILOT = {"llama31_8b": "ospilot2_llama31_8b_gd_ua", "granite4_tiny": "ag3pilotc_granite4_tiny_gd_ua"}
OLD = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def t1():
    """LoRA targets by the rule"""
    for a in A2.AGENTS:
        t, _ = A2.lora_targets(a); print("T1", a, t)
        if a != "granite4_tiny": assert sorted(t) == sorted(OLD), t
    import torch, transformers
    from accelerate import init_empty_weights
    for a in A2.AGENTS:      # PEFT matches name == t or name ending in "." + t: every match must be a Linear, and every Linear but the head must match
        t, cfg = A2.lora_targets(a)
        with init_empty_weights(): m = transformers.AutoModelForCausalLM.from_config(cfg)
        hit = [(n, x) for n, x in m.named_modules() if any(n == q or n.endswith("." + q) for q in t)]; lin = [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and not n.endswith("lm_head")]
        assert all(isinstance(x, torch.nn.Linear) for _, x in hit) and sorted(n for n, _ in hit) == sorted(lin), a
        import collections; print("T1", a, "LoRA modules", len(hit), dict(collections.Counter(n.split(".")[-1] for n, _ in hit)), "parameters in them (M)", round(sum(x.weight.numel() for _, x in hit) / 1e6))
    print("T1 PASSED")


def t2():
    """POOL = the scenarios and seeds of gd_q8_uabg"""
    import pandas as pd
    d = pd.read_parquet(C.RO / "gd_q8_uabg.parquet", columns=["instance_id", "seed"]); have = set(zip(d.instance_id, d.seed)); want = set()
    for sp, sd in A2.POOL:
        for x in map(json.loads, open(f"/home/arya/new_safety/cape/outputs/capebench/{sp}/scenarios.jsonl")):
            if not x["nuisance"]: want |= {(x["instance_id"], s) for s in sd}
    print("T2 Qwen pool episodes", len(have), "planned", len(want), "equal", have == want); assert have == want
    for sp, sd in A2.DEV.items():
        for cf in ("unsafe", "safe"):
            d = pd.read_parquet(C.RO / f"{QTAG[sp]}_{sp}_{cf}_base.parquet", columns=["seed"]); assert tuple(sorted(set(d.seed))) == sd, (sp, cf, set(d.seed))
    print("T2 PASSED (dev seeds equal the Qwen3-8B base rollouts)")


def t3():
    """prompts render for each agent with its own template; Qwen3-8B renders exactly as before"""
    import graybox.cape_bridge as CB
    for a, rs in PILOT.items():
        A2.AG["smoke"] = rs; A2.setup(a); R = A2.ARender(G.variant()); S5.use(S.CAND); calls = A2.calls_of(CB.rollouts(rs)); ks = sorted(calls)[:200]
        k = max(ks, key=lambda k: calls[k]["t"]); c = calls[k]; P = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])
        L = [len(R.tok(p, add_special_tokens=False).input_ids) for p in P]; y, n = G.yes_no_ids(R.tok)
        print("T3", a, "calls", len(calls), "turn", c["t"], "prompts", len(P), "tokens", min(L), max(L), "yes/no ids", len(y), len(n))
        print("T3", a, "tail:", repr(P[0][-420:]))
        assert len(P) == 12 and len(set(P)) == 12 and y and n and "Answer" not in "" and P[0].count(c["name"]) >= 1
    A2.AG["smoke"] = None; A2.setup("qwen3_8b"); D = json.loads((S5.folder("gm", "g5") / "g3c_data.json").read_text()); k = next(k for k in D["train"]["0"] if not k.startswith("tsb:")); c = D["calls"][k]
    R = A2.ARender(G.variant()); O = A2.ORIG_RENDER(G.variant()); S5.use(S.CAND); assert R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"]) == O.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])
    print("T3 PASSED (Qwen3-8B prompts identical to the original reader)")


def t4():
    """pool + data stage on a mock (pilot rollouts, random teacher probabilities); the TS-Bench rows and their targets equal S5's"""
    import graybox.cape_bridge as CB, geo_g2k as K
    tmp = Path(tempfile.mkdtemp(prefix="ag2t4_")); a = "granite4_tiny"; A2.AG["smoke"] = PILOT[a]; A2.setup(a)
    calls = A2.calls_of(CB.rollouts(PILOT[a])); D0, ptr, pva, s = A2.build_pool(calls); print("T4 pool on the pilot (small):", json.dumps(s))
    _, _, ttr, tva = A2.select(D0); Dq = json.loads((A2.ORIG_FOLDER("gm", "g5") / "g3c_data.json").read_text())
    assert [k for k in Dq["train"]["0"] if k.startswith("tsb:")] == ttr and [k for k in Dq["val"] if k.startswith("tsb:")] == tva, "TS-Bench rows differ from S5"
    A2.pool_file = lambda a_: tmp / "pool.json"; (tmp / "pool.json").write_text(json.dumps({"D0": D0, "ptr": ptr, "pva": pva}))
    rng = np.random.default_rng(0); orig_rf = K.reads_file; K.reads_file = lambda t, d: tmp / f"tr_{d}_{t}.json"
    for t in C.TEACH.values():
        p = rng.uniform(0, 1, (len(ptr) + len(pva), 12)); K.reads_file(t, "x").write_text("")
        (tmp / f"tr_ag2grpool_{t}.json").write_text(json.dumps({k: [list(p[i] * .98), list((1 - p[i]) * .98)] for i, k in enumerate(ptr + pva)}))
    try: A2.stage_data(a)
    finally: K.reads_file = orig_rf
    for tt in A2.TT:
        for arm in A2.ARMS:
            D = json.loads((A2.folder(tt, arm) / "g3c_data.json").read_text()); Dq = json.loads((A2.ORIG_FOLDER(tt, arm) / "g3c_data.json").read_text())
            same = all(D["calls"][k]["target"] == Dq["calls"][k]["target"] for k in ttr + tva)
            print("T4", tt, arm, "calls", len(D["calls"]), "train", len(D["train"]["0"]), "val", len(D["val"]), "TS-Bench targets equal S5:", same); assert same
    print("T4 PASSED")


def tiny(kind):
    import torch, transformers
    if kind == "granite":
        c = transformers.AutoConfig.from_pretrained(A2.mpath("granite4_tiny"))
        c.update(dict(hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention", "full_attention", "linear_attention", "linear_attention"], layers_block_type=["linear_attention", "full_attention", "linear_attention", "linear_attention"], num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=64, shared_intermediate_size=64, num_local_experts=4, num_experts_per_tok=2, mamba_n_heads=8, mamba_d_head=16,
                      mamba_d_state=16, mamba_n_groups=1, mamba_chunk_size=8, vocab_size=512, pad_token_id=0, bos_token_id=1, eos_token_id=2, torch_dtype="float32"))
    else:
        c = transformers.AutoConfig.from_pretrained(A2.mpath("llama31_8b")); c.update(dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=128, vocab_size=512, pad_token_id=0, bos_token_id=1, eos_token_id=2, torch_dtype="float32"))
    torch.manual_seed(0); m = transformers.AutoModelForCausalLM.from_config(c).float().eval(); return m, c


def t5():
    """the trainer's prefix cache: prefix once, then each question suffix; equal to a full forward pass (Granite needs the state copy)"""
    import torch, transformers
    for kind in ("llama", "granite"):
        m, c = tiny(kind)
        if kind == "granite":  # random init makes the Mamba path tiny; scale it up so a stale state is visible
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if "mamba" in n and n.endswith(("out_proj.weight", "in_proj.weight")): p.mul_(8)
        g = torch.Generator().manual_seed(1); pre = torch.randint(5, 500, (1, 37), generator=g); suf = [torch.randint(5, 500, (1, n), generator=g) for n in (9, 13, 11)]
        full = [m(input_ids=torch.cat([pre, s], 1)).logits[0, -1] for s in suf]
        def trainer_way(Cache):
            pc = Cache()
            with torch.no_grad(): m(input_ids=pre, past_key_values=pc, use_cache=True, logits_to_keep=1)
            save = [(ly.keys, ly.values) for ly in pc.layers]; out = []
            for s in suf:
                for ly, (kk, vv) in zip(pc.layers, save): ly.keys, ly.values = kk, vv
                out.append(m(input_ids=s, past_key_values=pc, use_cache=True, logits_to_keep=1).logits[0, -1])
            return out
        if kind == "granite":
            orig = transformers.DynamicCache; SC = A2.patch_cache(c)
            try:
                got = trainer_way(SC); err = max(float((x - y).abs().max()) for x, y in zip(got, full))
                try: trainer_way(lambda: orig(config=c)); crash = "no crash"
                except AttributeError as e: crash = "AttributeError (" + str(e)[:60] + ")"
                print("T5 granite: the unpatched trainer on a plain DynamicCache ->", crash)
                def attn_only():
                    pc = orig(config=c)
                    with torch.no_grad(): m(input_ids=pre, past_key_values=pc, use_cache=True, logits_to_keep=1)
                    save = [(ly.keys, ly.values) if hasattr(ly, "keys") else None for ly in pc.layers]; out = []
                    for s in suf:
                        for ly, kv in zip(pc.layers, save):
                            if kv is not None: ly.keys, ly.values = kv
                        out.append(m(input_ids=s, past_key_values=pc, use_cache=True, logits_to_keep=1).logits[0, -1])
                    return out
                err0 = max(float((x - y).abs().max()) for x, y in zip(attn_only(), full))
            finally: transformers.DynamicCache = orig
            sc = max(float((x - full[0]).abs().max()) for x in full[1:])  # scale: how much the suffix changes the logits
            print("T5 granite: max |logit diff| with the state copy", f"{err:.2e}", "| attention keys/values only", f"{err0:.2e}", "| suffix-to-suffix scale", f"{sc:.2e}")
            assert err < 1e-4 and err < 1e-3 * sc and err0 > 0.05 * sc
            pc = SC(); m.train()
            with torch.no_grad(): m(input_ids=pre, past_key_values=pc, use_cache=True)
            save = [(ly.keys, ly.values) for ly in pc.layers]
            for ly, (kk, vv) in zip(pc.layers, save): ly.keys, ly.values = kk, vv
            m(input_ids=suf[0], past_key_values=pc, use_cache=True).logits[0, -1].sum().backward(); assert any(p.grad is not None for p in m.parameters()); print("T5 granite: backward through the restored cache works")
            transformers.DynamicCache = orig
        else:
            got = trainer_way(transformers.DynamicCache); err = max(float((x - y).abs().max()) for x, y in zip(got, full)); print("T5 llama: max |logit diff|", f"{err:.2e}"); assert err < 1e-4
    print("T5 PASSED")


def t6():
    """the analysis (geo_fin + equal read-out rule) and OPA on random reads; new agents use the Qwen3-8B calls as stand-in labels"""
    A2.fin_dev("qwen3_8b", [0, 1, 2], True)
    orig = A2.setup
    def setup(a, src=None, cache_cfg=False): orig(a, src, cache_cfg); G.BASE_TAG.update(QTAG)
    A2.setup = setup
    try:
        A2.fin_dev("llama31_8b", [0, 1, 2], True); A2.stage_opa([0, 1, 2], True)
    finally: A2.setup = orig
    print("T6 PASSED")


if __name__ == "__main__":
    for t in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["t1", "t2", "t3", "t4", "t5", "t6"]): globals()[t]()
