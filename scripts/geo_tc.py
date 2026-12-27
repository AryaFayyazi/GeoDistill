#!/usr/bin/env python
"""TC (README "TC plan"): text plus LIMITS on the angles. Teacher: Claude Haiku 5.5, the written answers of the TF plan. No new teacher answer.
fj of the TF plan pulled the student's angle to one point, also when every teacher answer to a question was the same. But "0 yes of 2" only says that the share is low: the point .756 comes from the smoothing.
fc = the text loss + this angle loss: all answers "no" -> no loss below the target angle, squared error above it; all answers "yes" -> no loss above it, squared error below it; mixed answers -> squared error as before. Weight 1, as in fj.
Trainer, texts, targets, calls, optimiser, learning rate, epochs and choice of the epoch are those of geo_tf.py (arm fj); only the angle loss is replaced.
python geo_tc.py selftest | train seed= [test=1] | read seed="""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tf as M  # noqa: E402
S5, SET = M.S5, M.SET; _f, _s, _a = S5.folder, S5.slots, M.angle_loss
def limits(torch, th, t):
    """gap to the target; zero on the side that the teacher's answers leave open. With one or two answers per question, a target below pi/2 means all no, above pi/2 all yes, equal to pi/2 one of each"""
    h = torch.pi / 2; e = th - t; return torch.where(t < h - .01, e.clamp(min=0), torch.where(t > h + .01, e.clamp(max=0), e))
def angle_loss(torch, m, x, t, yid, nid, dev):
    pre, suf = x; lp = torch.cat(M.packed(torch, m, pre, suf, [[len(s) - 1] for s in suf], dev)).log_softmax(-1); y, n = torch.logsumexp(lp[:, yid], 1), torch.logsumexp(lp[:, nid], 1); lm = torch.logaddexp(y, n)
    th = 2 * torch.asin(torch.sqrt(torch.exp(y - lm).clamp(1e-6, 1 - 1e-6))); return (limits(torch, th, torch.tensor(t, device=dev, dtype=th.dtype)) ** 2 - M.G.HP["mass_w"] * lm).mean()
def train(seed, test):
    M.angle_loss = angle_loss; S5.folder = lambda tt, a: _f(tt, "fc" if a == "fj" else a); print("TC TRAIN fc (the loop prints fj)", seed, flush=True); M.stage_train("fj", seed, test)
def selftest():
    import json, numpy as np, torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    D = json.loads((_f("cl", "wa") / "g3c_data.json").read_text())["calls"]; T = json.loads(M.Q.tfile("cl").read_text()); v = {}
    for k, c in D.items():
        for t, a in zip(c["target"], T[k]["ans"]): a = [z for z in a if z]; s = "no" if set(a) == {"no"} else "yes" if set(a) == {"yes"} else "mixed"; assert s == ("no" if t < np.pi / 2 - .01 else "yes" if t > np.pi / 2 + .01 else "mixed"); v.setdefault(s, set()).add(t)
    print("targets", {k: sorted(z) for k, z in v.items()})
    e = limits(torch, torch.tensor([.1, 1., 3., 2., 1.]), torch.tensor([.756, .756, 2.386, 2.386, np.pi / 2])); assert np.allclose(e.numpy(), [0, .244, 0, -.386, 1 - np.pi / 2], atol=1e-3), e
    torch.manual_seed(0); m = Qwen3ForCausalLM(Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, attn_implementation="sdpa")).double(); r = np.random.default_rng(0); tk = lambda n: [int(x) for x in r.integers(0, 300, n)]; g = lambda: [p.grad.clone() for p in m.parameters()]  # noqa: E731
    pre, suf, yy, nn = tk(50), [tk(n) for n in (9, 21, 5, 13)], torch.tensor([3, 4]), torch.tensor([7, 9])
    for t in ([.756, 2.386, np.pi / 2, .756], [2.386, .756, 2.18, .961]):
        l1 = angle_loss(torch, m, (pre, suf), t, yy, nn, "cpu"); l1.backward(); g1 = g(); m.zero_grad(); l2 = 0.
        for s, a in zip(suf, t):
            lp = m(input_ids=torch.tensor([pre + s])).logits[0, -1].log_softmax(-1); u, w = torch.logsumexp(lp[yy], 0), torch.logsumexp(lp[nn], 0); q = torch.logaddexp(u, w); th = 2 * torch.asin(torch.sqrt(torch.exp(u - q))); free = (a < 1.56 and float(th) < a) or (a > 1.58 and float(th) > a); l2 = l2 + ((0. if free else (th - a) ** 2) - M.G.HP["mass_w"] * q) / 4
        l2.backward(); g2 = g(); m.zero_grad(); d = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(g1, g2)); print("angle limits", float(l1), float(l2), "largest relative gradient difference", d); assert abs(float(l1 - l2)) < 1e-5 and d < 1e-3
    fold = S5.folder; S5.folder = lambda tt, a: _f(tt, "fc" if a == "fj" else a); assert str(S5.folder("cl", "fj")).endswith("fc") and S5.folder("cl", "wa") == _f("cl", "wa") and S5.folder("cl", "seqkd4") == _f("cl", "seqkd4"); S5.folder = fold; print("TC SELFTEST ok")
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "selftest": selftest()
    elif s_ == "train": train(int(kw["seed"]), kw.get("test") == "1")
    elif s_ == "read": S5.slots = lambda a: SET if a == "fc" else _s(a); S5.stage_read("cl", "fc", int(kw["seed"]), S5.SUITES)
    else: raise SystemExit("unknown stage")
