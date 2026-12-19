#!/usr/bin/env python
"""S5G (README "S5G plan"): GAD (arXiv 2511.10643), our adaptation, on GeoOPD's OWN four questions. Development, seed 0. Follow-up of S5D.
Start = the seqkd4 adapter of S5D. A discriminator (Qwen3-8B + its own LoRA) learns to tell the teacher's assessment from the student's one;
its score is the GRPO reward of the student's on-policy assessments. 4 rounds x 400 calls x 4 questions x 4 rollouts, no KL term (as in BX).
The discriminator starts with a warm-up on 800 other calls (rollouts of the start adapter), then is updated after each round on that round's rollouts.
Selection, label-free and the same as for soda4: student learning rate {5e-6, 2e-5} x stopping round {1..4} with the smallest squared angle
error to the g5 teacher targets on the validation calls. Read-outs: vr (gad4vr) and the one-word reads of S5 (gad4).
python geo_s5g.py stage=warm tt= | rl tt= lr= | select tt= | read tt= | readvr tt= | analyze [test=1]   (test=1 on warm / rl = GPU smoke)"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5d as Q  # noqa: E402
from geo_s5d import B, G, S5, Z  # noqa: E402
LRS = (5e-6, 2e-5); ROUNDS, PER, WARM, NG = 4, 400, 800, 4; DLR_W, DLR = 1e-4, 2e-5; SEED = 0; RES = "/home/arya/geodistill/results/geo_s5g"; NEW = ("gad4", "gad4vr"); TEST = False
def base(tt): d = S5.folder(tt, "gad4") / ("smoke" if TEST else "."); d.mkdir(parents=True, exist_ok=True); return d
def rdir(tt, lr): d = base(tt) / f"rl_lr{lr:g}"; d.mkdir(parents=True, exist_ok=True); return d
def start(tt): return S5.folder(tt, "seqkd4") / "lora_g3c_geo_s0"
def keys(D, r):
    """round r = -1: the warm-up calls; r >= 0: the calls of round r. One fixed random order; no call is used twice."""
    ks = D["train"][str(SEED)]; o = np.random.default_rng(9701).permutation(len(ks)); a, b = (0, WARM) if r < 0 else (WARM + r * PER, WARM + (r + 1) * PER); assert b <= len(ks)
    return [ks[i] for i in o[a:b]][:6 if TEST else None]
def gen_dir(tt, lr, r): return start(tt) if r == 0 else rdir(tt, lr) / f"gen_{r}"
def roll(tt, adapter, r, f):
    if f.exists(): return
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    D = Q.D0(tt); ks = keys(D, r); R, llm = Q.llm_(True); P = [Z.s_prompt(R, B.item(D["calls"][k]), None, fr) for k in ks for fr in Q.FR]
    out = llm.generate(P, SamplingParams(n=NG, max_tokens=B.MAXGEN, temperature=1.0, seed=1000 + r), lora_request=LoRARequest("gen", 1, str(adapter)), use_tqdm=False)
    res = {k: [[{"text": x.text.strip(), "ids": list(x.token_ids)} for x in o.outputs] for o in out[4 * i:4 * i + 4]] for i, k in enumerate(ks)}; f.write_text(json.dumps(res))
    print("S5G ROLL", tt, f.parent.name, r, len(ks), "parsed", round(float(np.mean([B.answer(x["text"]) is not None for v in res.values() for q in v for x in q])), 3), flush=True)
def teach(TD, k, r):
    """one parsed teacher assessment per question; its number alternates with the round"""
    return [(q * 2)[(r + 1) % len(q)] if q else None for q in Q.good(TD[k])]
def dprep(L, c, texts):
    """discriminator prompts of one call: texts[q] = list of assessments -> (common prefix, rests[q][j]) or None"""
    ids = [[L.ids(Z.s_prompt(L.R, B.item(c), [{"role": "assistant", "content": t}, {"role": "user", "content": B.DQ}], fr)) for t in ts] for fr, ts in zip(Q.FR, texts)]; fl = [x for q in ids for x in q]
    if max(map(len, fl)) > G.HP["max_prompt"]: return None
    pre, rest = Q.split(fl); it = iter(rest); return pre, [[next(it) for _ in q] for q in ids]
def disc(tt, adapter, r, rollf, out, lr):
    """Bradley-Terry loss: the teacher's assessment above each student assessment of the same question. One pass."""
    if out.exists(): return
    S5.patch(); D, TD, RO = Q.D0(tt), json.loads(Q.tfile(tt).read_text()), json.loads(rollf.read_text()); L = B.LM(adapter=adapter, trainable=True); ks = [k for k in RO if all(Q.good(TD[k]))]; ls = L.torch.nn.functional.logsigmoid
    def loss(k):
        x = dprep(L, D["calls"][k], [[t] + [z["text"] for z in q] for t, q in zip(teach(TD, k, r), RO[k])])
        if x is None: return None
        pc = L.prefix(x[0])
        def one(q): s = [L.yes_margin(pc, y) for y in q]; return -sum(ls(s[0] - v) for v in s[1:]) / (len(s) - 1)
        return Q.back(L, [(lambda q=q: one(q)) for q in x[1]])
    d, tag = out.parent, f"disc_tmp_{out.name}"; B.run_epochs(L, ks, [], loss, lr, 1, tag, d, SEED, keep_best=False); shutil.move(str(d / f"lora_{tag}"), str(out)); shutil.rmtree(d / f"lora_{tag}_e1"); print("S5G DISC", tt, out.parent.name, out.name, "calls", len(ks), flush=True)
def reward(tt, adapter, r, rollf, f):
    """score of each rollout; also the share of (teacher, rollout) pairs that the discriminator orders correctly on these calls, which it has not seen"""
    if f.exists(): return
    S5.patch(); D, TD, RO = Q.D0(tt), json.loads(Q.tfile(tt).read_text()), json.loads(rollf.read_text()); L = B.LM(adapter=adapter, trainable=False); L.m.eval(); rew, acc = {}, []
    with L.torch.no_grad():
        for k, v in RO.items():
            te = teach(TD, k, r); x = dprep(L, D["calls"][k], [([t] if t else []) + [z["text"] for z in q] for t, q in zip(te, v)])
            if x is None: continue
            pc = L.prefix(x[0]); s = [[float(L.yes_margin(pc, y)) for y in q] for q in x[1]]; acc += [float(z[0] > y) for t, z in zip(te, s) if t for y in z[1:]]; rew[k] = [z[1:] if t else z for t, z in zip(te, s)]
    f.write_text(json.dumps(rew)); print("S5G REWARD", tt, f.parent.name, r, "calls", len(rew), "discriminator accuracy on new calls", round(float(np.mean(acc)), 3), flush=True)
def adv(w): w = np.array(w, float); return None if w.std() < 1e-6 else (w - w.mean()) / (w.std() + 1e-4)
def grpo(tt, lr, r):
    d = rdir(tt, lr); out = d / f"gen_{r + 1}"
    if out.exists(): return
    S5.patch(); D, RO, RW = Q.D0(tt), json.loads((d / f"roll_{r}.json").read_text()), json.loads((d / f"rew_{r}.json").read_text()); L = B.LM(adapter=gen_dir(tt, lr, r), trainable=True)
    def loss(k):
        x = Q.prep(L, D, k, [[list(z["ids"]) for z in q] for q in RO[k]])
        if x is None: return None
        pre, rest, tx = x; pc = L.prefix(pre); T = [(lambda s=s, t=t, a=float(a): -a * Q.logp(L, pc, s, t).mean()) for s, q, w in zip(rest, tx, RW[k]) if adv(w) is not None for t, a in zip(q, adv(w))]
        return Q.back(L, T) if T else None
    tag = f"gen_tmp_{r}"; B.run_epochs(L, list(RW), [], loss, lr, 1, tag, d, SEED, keep_best=False); shutil.move(str(d / f"lora_{tag}"), str(out)); shutil.rmtree(d / f"lora_{tag}_e1"); print("S5G GRPO", tt, lr, r, "done", flush=True)
def sub(**a): print("S5G RUN", a, flush=True); subprocess.run([sys.executable, str(Path(__file__).resolve())] + [f"{k}={v}" for k, v in a.items()] + (["test=1"] if TEST else []), check=True)
def stage_warm(tt): b = base(tt); sub(stage="_roll", tt=tt, r=-1); sub(stage="_disc", tt=tt, r=-1); assert (b / "disc_0" / "adapter_config.json").exists(); print("S5G WARM DONE", tt, flush=True)
def stage_rl(tt, lr):
    for r in range(1 if TEST else ROUNDS):
        for s in ("_roll",) + (("_disc",) if r else ()) + ("_rew", "_grpo"): sub(stage=s, tt=tt, lr=lr, r=r - 1 if s == "_disc" else r)
    print("S5G RL DONE", tt, lr, flush=True)
def step(st_, tt, lr, r):
    b = base(tt)
    if r < 0: return roll(tt, start(tt), -1, b / "roll_warm.json") if st_ == "_roll" else disc(tt, None, -1, b / "roll_warm.json", b / "disc_0", DLR_W)
    d = rdir(tt, lr); dd = lambda i: b / "disc_0" if i == 0 else d / f"disc_{i}"  # noqa: E731
    if st_ == "_roll": roll(tt, gen_dir(tt, lr, r), r, d / f"roll_{r}.json")
    elif st_ == "_rew": reward(tt, dd(r), r, d / f"roll_{r}.json", d / f"rew_{r}.json")
    elif st_ == "_disc": disc(tt, dd(r), r, d / f"roll_{r}.json", dd(r + 1), DLR)
    elif st_ == "_grpo": grpo(tt, lr, r)
def stage_select(tt):
    from vllm.lora.request import LoRARequest
    d = S5.folder(tt, "gad4")
    if (d / "select.json").exists(): return print("S5G SELECT exists", tt, flush=True)
    D = Q.D0(tt); C = [(lr, r) for lr in LRS for r in range(1, ROUNDS + 1)]; R, llm = Q.llm_(True); it = [B.item(D["calls"][k]) for k in D["val"]]; T = np.array([D["calls"][k]["target"] for k in D["val"]]); sc = {}
    for i, (lr, r) in enumerate([(LRS[0], 0)] + C): v = Q.vr(R, llm, it, LoRARequest(f"c{i}", i + 1, str(gen_dir(tt, lr, r)))); g = [j for j, x in enumerate(v) if x]; sc[f"{lr:g}_{r}"] = round(float(np.mean((np.array([Q.ang(v[j]) for j in g]) - T[g]) ** 2)), 5)
    lr, r = min(C, key=lambda z: sc[f"{z[0]:g}_{z[1]}"]); a = d / "lora_g3c_geo_s0"; a.symlink_to(gen_dir(tt, lr, r).relative_to(d)); (d / "g3c_geo_s0_log.json").write_text(json.dumps({"log": [], "kept_epoch": r, "lr": lr}))
    (d / "select.json").write_text(json.dumps({"err": sc, "lr": lr, "round": r})); print("S5G SELECT", tt, json.dumps(sc), "chosen", lr, r, "(round 0 = seqkd4, shown only)", flush=True)
def stage_analyze(test=False):
    """S5's analysis, unchanged except: arms = S5 arms + the text arms of S5D + gad4, gad4vr, and the GO_A rule."""
    src = Path(S5.__file__).read_text().split('if __name__ == "__main__":')[0]
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "harm", "v32", "t5", "g8", "seqkd4", "soda4", "seqkd4vr", "soda4vr", "gad4", "gad4vr", "own"):'), ('for tt in TT for a in ("q4", "ck", "harm", "v32"))', 'for tt in TT for a in ("gad4", "gad4vr"))'), ('print("S5", json.dumps(out)', 'print("S5G", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5G STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_D}_s')]
    for a, b in rep: assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5g_analyze", "__file__": S5.__file__}; exec(compile(src, "geo_s5_analyze_copy", "exec"), g); g.update(ARMS=S5.ARMS + Q.NEW + NEW, slots=lambda a: Q.SET if a in NEW else Q.slots(a), RES_D=RES); g["stage_analyze"]([SEED], test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_, tt, test = kw["stage"], kw.get("tt"), kw.get("test") == "1"; TEST = test and st_ != "analyze"; lr = float(kw.get("lr", LRS[0]))
    if st_ == "warm": stage_warm(tt)
    elif st_ == "rl": stage_rl(tt, lr)
    elif st_.startswith("_"): step(st_, tt, lr, int(kw["r"]))
    elif st_ == "select": stage_select(tt)
    elif st_ == "read": S5.stage_read(tt, "gad4", SEED, S5.SUITES)
    elif st_ == "readvr": Q.stage_readvr(tt, "gad4")
    elif st_ == "analyze": stage_analyze(test)
    else: raise SystemExit("unknown stage " + st_)
