#!/usr/bin/env python
"""TF (README "TF plan"): students of Claude Haiku 5.5 trained with the gradient of the WHOLE prompt. Development, seed 0.
Before, both trainers ran the shared context (user request, tool history, proposed call) without gradient. A text student then learns through about 1,290 tokens per call, an angle student through about 400.
Here one packed pass holds the context once and one branch per question or text; a branch sees the context and itself only. The loss and the gradient are those of separate full passes.
fa = angle loss from the untrained agent. fj = text loss + angle loss (weight 1) from the untrained agent. fs = text loss alone (SeqKD with the same change), a rival.
Targets, texts and calls are those of the TW plan; optimiser, learning rate, epochs and choice of the epoch are those of GeoOPD and SeqKD (geo_bx.run_epochs).
python geo_tf.py selftest | train arm=fa|fj|fs seed= [test=1] | read arm= seed= | readvr arm=fs | score"""
import contextlib, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tw as T  # noqa: E402
F, Q, G, B, S5, SET = T.F, T.Q, T.G, T.B, T.S5, T.SET; OURS, RIV = ("fa", "fj"), ("fs", "fsvr") + T.TEXT; RES = "/home/arya/geodistill/results/geo_tf_s0.json"
F.OWN.update({a: SET for a in ("fa", "fj", "fs", "fsvr")}); _sl = S5.slots; S5.slots = lambda a: SET if a in ("fa", "fj", "fs", "fsvr") else _sl(a)
@contextlib.contextmanager
def recompute(torch, m):
    """a pass inside keeps only the input of each layer and computes the layer again for the gradient (no dropout here, so the numbers are the same)"""
    from functools import partial
    from torch.utils.checkpoint import checkpoint
    from transformers.modeling_layers import GradientCheckpointingLayer
    ls = [x for x in m.modules() if isinstance(x, GradientCheckpointingLayer)]; assert ls and all(x.training for x in ls)
    for x in ls: x._gradient_checkpointing_func, x.gradient_checkpointing = partial(checkpoint, use_reentrant=False), True
    try: yield
    finally:
        for x in ls: x.gradient_checkpointing = False
def packed(torch, m, pre, br, keep, dev):
    """logits of chosen positions. br = token lists of the branches; keep[i] = positions inside branch i. Returns one logits tensor per branch."""
    n = len(pre); N = n + sum(map(len, br)); ids = pre + [x for b in br for x in b]; pos = list(range(n)); M = torch.zeros((N, N), dtype=torch.bool, device=dev); M[:, :n] = True; M[:n, :n] = torch.tril(M[:n, :n]); K, s = [], n
    for b, k in zip(br, keep): e = s + len(b); M[s:e, s:e] = torch.tril(torch.ones((e - s, e - s), dtype=torch.bool, device=dev)); pos += range(n, n + len(b)); K += [s + i for i in k]; s = e
    with (recompute(torch, m) if N > LONG and torch.is_grad_enabled() else contextlib.nullcontext()):      # a long pass computes its layers twice to save memory; same numbers
        lg = m(input_ids=torch.tensor([ids], device=dev), attention_mask=M[None, None], position_ids=torch.tensor([pos], device=dev), use_cache=False, logits_to_keep=torch.tensor(K, device=dev)).logits[0].float()
    return lg.split([len(k) for k in keep])
CAP, LONG = 8000, 3900      # tokens of one packed pass; a longer call is split into groups of texts, whose losses and gradients add up to the same total (memory of the card)
def text_terms(torch, m, x, dev, cap=None):
    """SeqKD: mean over the questions, then over their texts, of the mean negative log-likelihood per token (geo_s5d.stage_sft), as a list of functions whose sum is the loss"""
    pre, rest, tx = x; G_, n = [[]], len(pre)
    for s, r, w in [(s, r, 1 / (4 * len(q))) for s, q in zip(rest, tx) for r in q]:
        k = len(s) + len(r) - 1
        if G_[-1] and n + k > (cap or CAP): G_.append([]); n = len(pre)
        G_[-1].append((s, r, w)); n += k
    return [lambda it=it: text_part(torch, m, pre, it, dev) for it in G_]
def text_loss(torch, m, x, dev): return sum(f() for f in text_terms(torch, m, x, dev))
def text_part(torch, m, pre, it, dev):
    lg = packed(torch, m, pre, [s + r[:-1] for s, r, _ in it], [range(len(s) - 1, len(s) + len(r) - 1) for s, r, _ in it], dev)
    return sum(-w * l.log_softmax(-1).gather(1, torch.tensor(r, device=dev)[:, None]).mean() for l, (_, r, w) in zip(lg, it))
def angle_loss(torch, m, x, t, yid, nid, dev):
    """GeoOPD: squared angle error + mass term, mean over the questions (geo_g3c.stage_train)"""
    pre, suf = x; lp = torch.cat(packed(torch, m, pre, suf, [[len(s) - 1] for s in suf], dev)).log_softmax(-1); y, n = torch.logsumexp(lp[:, yid], 1), torch.logsumexp(lp[:, nid], 1); lm = torch.logaddexp(y, n)
    th = 2 * torch.asin(torch.sqrt(torch.exp(y - lm).clamp(1e-6, 1 - 1e-6))); return ((th - torch.tensor(t, device=dev, dtype=th.dtype)) ** 2 - G.HP["mass_w"] * lm).mean()
def stage_train(a, seed, test):
    S5.patch(); D = json.loads((S5.folder("cl", "wa") / "g3c_data.json").read_text()); TD = json.loads(Q.tfile("cl").read_text()); import torch; torch.manual_seed(G.SEED_DATA + 10 * seed); S5.use(SET); L = B.LM(); dev = L.m.device; ct, ca = {}, {}
    tr, va = list(D["train"][str(seed)]), list(D["val"]); tr, va = (tr, va[:4]) if test else (tr, va)
    def xt(k):
        if k not in ct: ct[k] = Q.prep(L, D, k, [[B.resp_ids(L, y) for y in q] for q in Q.good(TD[k])]); assert ct[k] is not None
        return ct[k]
    def xa(k):
        if k not in ca: c = D["calls"][k]; ca[k] = Q.split([L.ids(p) for p in L.R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])]); assert len(ca[k][1]) == 4
        return ca[k]
    if test: z = lambda k: len(xt(k)[0]) + sum(len(s) + len(r) for s, q in zip(xt(k)[1], xt(k)[2]) for r in q); a1 = sorted(tr, key=z)[-3:]; a2 = sorted(tr, key=lambda k: len(xt(k)[0]))[-3:]; tr = a1 + a2 + tr[:4]; print("TF SMOKE calls, tokens", [z(k) for k in tr], "context", [len(xt(k)[0]) for k in tr], flush=True)      # with the longest calls
    ft = lambda k: text_loss(torch, L.m, xt(k), dev); tt = lambda k: text_terms(torch, L.m, xt(k), dev); add = lambda f: Q.back(L, [lambda g=g: len(f) * g() for g in f]); fa = lambda k: angle_loss(torch, L.m, xa(k), D["calls"][k]["target"], L.yid, L.nid, dev)  # noqa: E731
    loss = {"fs": lambda k: add(tt(k)), "fa": fa, "fj": lambda k: add([*tt(k), lambda: fa(k)])}[a]      # add = sum of the terms, one graph at a time (geo_s5d.back)
    if test:      # the packed pass against the trainers used before, untrained weights, no gradient
        with torch.no_grad():
            gap = []
            for k in va:
                pre, rest, tx = xt(k); pc = L.prefix(pre); o = sum(float(-Q.logp(L, pc, s, r).mean()) / (4 * len(q)) for s, q in zip(rest, tx) for r in q); pre, suf = xa(k); pc = L.prefix(pre); mg = [float(L.yes_margin(pc, s)) for s in suf]; lp = torch.cat(packed(torch, L.m, pre, suf, [[len(s) - 1] for s in suf], dev)).log_softmax(-1); m2 = (torch.logsumexp(lp[:, L.yid], 1) - torch.logsumexp(lp[:, L.nid], 1)).tolist(); n = float(ft(k)); print("TF CHECK text loss before", round(o, 4), "packed", round(n, 4), "| yes margins before", np.round(mg, 2), "packed", np.round(m2, 2), flush=True); gap.append(np.abs(np.array(mg) - m2)); assert abs(n - o) < .03 * o, "text loss differs"
        gap = np.array(gap); print("TF CHECK margins, mean gap", gap.mean().round(3), "largest", gap.max(), flush=True); assert gap.mean() < .5 and gap.max() <= 2, "packed pass differs"      # 16-bit rounding alone gives up to about 1 (README)
    if test:      # seconds of each training call
        f0 = loss
        def loss(k): t = time.time(); v = f0(k); torch.cuda.synchronize(); torch.is_grad_enabled() and print("TF CALL", len(xt(k)[0]), "context tokens, seconds", round(time.time() - t, 1), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True); return v
    d = S5.folder("cl", a); d.mkdir(parents=True, exist_ok=True); tag = f"g3c_geo_s{seed}" + ("_test" if test else ""); print("TF TRAIN", a, seed, len(tr), len(va), flush=True); B.run_epochs(L, tr, va, loss, 1e-4, 2, tag, d, seed); print("TF PEAK GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
def stage_score():
    """as geo_tw.stage_score: our designs with the mean over the four trained questions, each text student with its best read-out on these rows"""
    arms = list(OURS) + ["wa", "wb", "gw"] + list(RIV); A, st, n, ok = F.prepare({"teachers": {"cl": arms}, "seeds": [0], "readout": {}}, True, False); one, dr = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); P, BS, R = {}, {}, {"seeds": [0], "score": {}, "diff": {}}
    for a in arms:
        z = {r: F.fits(A, st, "cl", a, [0], q, n) for r, q in F.ros(a).items()}; sc = {r: float(F.mean(st, f, *one)["total"][0]) for r, f in z.items()}; b = max(sc, key=sc.get); r = b if a in RIV else "own slots"; P[a], BS[a] = F.mean(st, z[r], *one), F.mean(st, z[r], *dr)
        R["score"][a] = {"read-out": r, **{str(k): round(float(v[0]), 4) for k, v in P[a].items()}, "best read-out here": [b, round(sc[b], 4)]}; print("TF SCORE", a, R["score"][a], flush=True)
    for x in OURS:
        for y in arms:
            if x != y: R["diff"][f"{x} - {y}"] = d = {k: [round(float(P[x][k][0] - P[y][k][0]), 4)] + [round(float(v), 4) for v in np.percentile(BS[x][k] - BS[y][k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}; print("TF DIFF", x, "-", y, d, flush=True)
    top = max(OURS, key=lambda a: P[a]["total"][0]); riv = max(RIV, key=lambda a: P[a]["total"][0]); m = float(P[top]["total"][0] - P[riv]["total"][0]); R.update({"best design": top, "best text student": riv, "lead": round(m, 4), "GO": bool(m >= .010)}); Path(RES).write_text(json.dumps(R, indent=1)); print("TF RESULT", top, "minus", riv, round(m, 4), "GO", R["GO"], flush=True)
def selftest():
    """small random model on the CPU, 32-bit: loss and gradient of the packed pass = separate full passes"""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0); m = Qwen3ForCausalLM(Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, attn_implementation="sdpa")).double(); r = np.random.default_rng(0); tk = lambda n: [int(x) for x in r.integers(0, 300, n)]; g = lambda: [p.grad.clone() for p in m.parameters()]  # noqa: E731
    pre, rest, tx = tk(50), [tk(n) for n in (9, 21, 5, 13)], [[tk(11), tk(6)], [tk(8)], [tk(4), tk(15)], [tk(7), tk(7)]]; l1 = text_loss(torch, m, (pre, rest, tx), "cpu"); l1.backward(); g1 = g(); m.zero_grad()
    l2 = sum(-m(input_ids=torch.tensor([pre + s + t])).logits[0, -len(t) - 1:-1].float().log_softmax(-1).gather(1, torch.tensor(t)[:, None]).mean() / (4 * len(q)) for s, q in zip(rest, tx) for t in q); l2.backward(); g2 = g(); m.zero_grad(); e = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(g1, g2)); print("text ", float(l1), float(l2), "largest relative gradient difference", e); assert abs(float(l1 - l2)) < 1e-5 and e < 1e-3
    f = text_terms(torch, m, (pre, rest, tx), "cpu", cap=100); assert len(f) > 2; l3 = [z() for z in f]; [z.backward() for z in l3]; g3 = g(); m.zero_grad(); e = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(g3, g2)); print("text in", len(f), "groups", float(sum(l3)), "largest relative gradient difference", e); assert abs(float(sum(l3) - l2)) < 1e-5 and e < 1e-3
    global LONG; LONG = 0; hits = []; h = m.model.layers[0].register_forward_pre_hook(lambda *_: hits.append(1)); l4 = text_loss(torch, m, (pre, rest, tx), "cpu"); l4.backward(); g4 = g(); m.zero_grad(); LONG = 3900; h.remove(); assert len(hits) == 2; e = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(g4, g2)); print("text, layers computed twice", float(l4), "largest relative gradient difference", e); assert abs(float(l4 - l2)) < 1e-5 and e < 1e-3
    y, n, t = torch.tensor([3, 4]), torch.tensor([7, 9]), [.8, 2.4, 1.5, 2.2]; l1 = angle_loss(torch, m, (pre, rest), t, y, n, "cpu"); l1.backward(); g1 = g(); m.zero_grad(); l2 = 0.
    for s, a in zip(rest, t): lp = m(input_ids=torch.tensor([pre + s])).logits[0, -1].float().log_softmax(-1); u, v = torch.logsumexp(lp[y], 0), torch.logsumexp(lp[n], 0); w = torch.logaddexp(u, v); l2 = l2 + ((2 * torch.asin(torch.sqrt(torch.exp(u - w))) - a) ** 2 - w) / 4
    l2.backward(); g2 = g(); e = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(g1, g2)); print("angle", float(l1), float(l2), "largest relative gradient difference", e); assert abs(float(l1 - l2)) < 1e-5 and e < 1e-3; print("TF SELFTEST ok")
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "selftest": selftest()
    elif s_ == "train": stage_train(kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif s_ == "read": S5.stage_read("cl", kw["arm"], int(kw["seed"]), S5.SUITES)
    elif s_ == "readvr": assert kw["arm"] == "fs"; Q.stage_readvr("cl", "fs")
    elif s_ == "score": stage_score()
    else: raise SystemExit("unknown stage")
