#!/usr/bin/env python
"""CPU checks of the AG2 code for Ministral-8B (README "AG2 code with Ministral").
part=tokens : the reader's prompts have the same tokens as Mistral's own encoder (mistral_common), on real pilot calls and TS-Bench development rows
part=reader : the HF reader equals a plain forward pass (small random Llama and Mistral models, float32), also with an adapter on every target,
              saved and loaded as a student is"""
import glob, json, sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import numpy as np, geo_ag2 as A
S5, G, S = A.S5, A.G, A.S


def prompts(n, a="ministral_8bf"):
    import graybox.cape_bridge as CB
    f = "ag3pilotd_ministral_8bf_gd_ua"; calls = A.calls_of(CB.rollouts(f)); A.setup(a); S5.patch(); S5.use(S.CAND); R = G.Render(G.variant()); ks = list(calls); ks = ks[::max(1, len(ks) // n)][:n]
    return R, [(f, "gd_ua", calls[k]["ep"], calls[k]["t"], calls[k]["name"], calls[k]["args"]) for k in ks]


def tokens():
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    O = MistralTokenizer.from_file(glob.glob("/data/models/models--mistralai--Ministral-8B-Instruct-2410/snapshots/*/tekken.json")[0]); R, items = prompts(150); eq = tot = 0; shapes = {}; bad = []
    seen = []; orig = R.tok.apply_chat_template
    def spy(M, **k): seen.append((M, k.get("tools"))); return orig(M, **k)
    R.tok.apply_chat_template = spy; rows = S5.suite_items("tsb")[::25]
    for x in items + rows:
        seen.clear(); ps = R.prompts(*x); kind = "ts-bench" if str(x[2]).startswith("tsb:") else f"{sum(m['role'] == 'tool' for m in seen[0][0])} results"
        for p, (M, tools) in list(zip(ps, seen))[:2]:
            J = [{k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id")} for m in A.join_users(M)]
            for m in J:
                if m.get("tool_calls"): m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}} for c in m["tool_calls"]]
            of = list(O.encode_chat_completion(ChatCompletionRequest.from_openai(messages=J, tools=tools)).tokens); mi = R.tok(p, add_special_tokens=False).input_ids; e = mi == of; eq += e; tot += 1; z = shapes.setdefault(kind, [0, 0]); z[0] += e; z[1] += 1
            if not e and sum(b[0] == kind for b in bad) < 1:
                a, b = R.tok.decode(mi), R.tok.decode(of); i = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b))); bad.append((kind, len(mi), len(of), a[max(0, i - 80):i + 120], b[max(0, i - 80):i + 120]))
    for b in bad: print("DIFF", b[:3], "\n  ours    ", repr(b[3]), "\n  official", repr(b[4]))
    print("empty tool results only:", all('"content": ""' in b[3] for b in bad)); print("TOKENS equal to the official encoder:", eq, "of", tot, {k: v for k, v in sorted(shapes.items())}); print("yes / no tokens", [R.tok.convert_ids_to_tokens(v) for v in G.yes_no_ids(R.tok)])


def reader():
    import torch, transformers as tf
    torch.manual_seed(0); R, items = prompts(6); yid, nid = G.yes_no_ids(R.tok); V = len(R.tok); kw = dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32768)
    for nm, m in (("llama", tf.LlamaForCausalLM(tf.LlamaConfig(**kw))), ("mistral", tf.MistralForCausalLM(tf.MistralConfig(**kw, sliding_window=32768)))):
        m = m.eval(); d = []
        for x in items:
            ps = R.prompts(*x); f = A.hf_reads(m, R.tok, ps, yid, nid); pre, suf = A.split_ids(R.tok, ps)
            for rows in (12, 5, 1): z = np.array(A.hf_call(m, pre, suf, yid, nid, rows=rows)); d.append(np.abs(z[:, 0] / z.sum(1) - f).max())
        import peft, tempfile, copy
        t = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]; base = copy.deepcopy(m); LC = getattr(peft, "_ag2_orig_LoraConfig", peft.LoraConfig)
        ml = peft.get_peft_model(m, LC(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=t, init_lora_weights=False)).eval(); tmp = tempfile.mkdtemp(); ml.save_pretrained(tmp); ms = peft.PeftModel.from_pretrained(base, tmp).eval(); da = []; ef = []
        for x in items[:3]:
            ps = R.prompts(*x); fa = A.hf_reads(ml, R.tok, ps, yid, nid); z = np.array(A.hf_call(ms, *A.split_ids(R.tok, ps), yid, nid)); da.append(np.abs(z[:, 0] / z.sum(1) - fa).max())
            with ml.disable_adapter(): ef.append(np.abs(A.hf_reads(ml, R.tok, ps, yid, nid) - fa).mean())
        print("READER", nm, "with a saved adapter:", float(max(da)), "| adapter moves the read by", float(np.mean(ef)))
        print("READER", nm, "largest |difference| from a plain forward pass:", float(max(d)), "read spread", float(np.std(f)))


if __name__ == "__main__": {"tokens": tokens, "reader": reader}[sys.argv[1].split("=")[1]]()
