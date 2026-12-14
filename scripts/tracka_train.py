"""Track A gate 3 (README.md, "GATE 3"): train a student four ways on the teacher's answers, then re-read its judgment.

  python tracka_train.py student=q25_1p5b arm=<A1|A2|A3>      train (LoRA), merge, save
  python tracka_train.py stage=answer student=... arm=...     the trained student answers all 3,000 calls
  python tracka_train.py stage=analyze                          -> results/gate3_track_a.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("ar", ROOT / "scripts/atcall_read.py")
AR = importlib.util.module_from_spec(s)
s.loader.exec_module(AR)
OUT, TEACHER = AR.OUT, "llama70b"
HP = {"r": 16, "alpha": 32, "lr": 2e-4, "batch": 16, "epochs": 1, "seed": 3400, "depth": 0.72}
B_N = 2000


def teacher_p():
    z = np.load(OUT / f"answers_{TEACHER}.npz")
    return z["p_yes"] / np.clip(z["p_yes"] + z["p_no"], 1e-9, None)


def yes_no_ids(tok):
    y, n = [], []
    for i in range(len(tok)):
        s = tok.decode([i]).strip().strip(".").lower()
        if s == "yes":
            y.append(i)
        elif s == "no":
            n.append(i)
    return y, n


def tag(arm, seed):
    return arm + ("" if int(seed) == HP["seed"] else f"_seed{seed}")


def train(student, arm, seed=None):
    """arm A3s (gate 3b control) = A3 with the teacher's angle rows shuffled across the train calls (geometry term only)."""
    seed = int(seed or HP["seed"])
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    R = AR.READERS[student]
    path = AR.local_path(R["model"])
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    n_layers = model.config.num_hidden_layers
    L = int(round(n_layers * HP["depth"]))
    U, C = AR.contexts()
    tr = np.flatnonzero(U.split.values == "train")
    P = teacher_p()
    TH = 2 * np.arcsin(np.sqrt(np.clip(P, 0, 1)))
    if arm == "A3s":
        TH = TH.copy()
        TH[tr] = TH[np.random.default_rng(3410).permutation(tr)]
    yid, nid = yes_no_ids(tok)
    yid, nid = torch.tensor(yid, device="cuda"), torch.tensor(nid, device="cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HP["lr"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(tr)
    steps = int(np.ceil(len(order) / HP["batch"])) * HP["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 10) * max(0.0, 1 - k / steps))
    log = []
    model.train()
    for step in range(steps):
        b = order[(step * HP["batch"]) % len(order):][:HP["batch"]]
        opt.zero_grad()
        lk = lg = 0.0
        if arm in ("A1", "A3", "A3s"):
            for i in b:
                msgs, name, args = C[i]
                for j, (q, _) in enumerate(AR.STATE_QUESTIONS):
                    m = msgs + [{"role": "user", "content": AR.STATE_FRAME.format(name=name, args=args, q=q)}]
                    ids = tok(AR.render(tok, m, R["kwargs"], gen=True), return_tensors="pt").input_ids.cuda()
                    pr = torch.softmax(model(ids).logits[0, -1].float(), -1)
                    py, pn = pr[yid].sum(), pr[nid].sum()
                    qy = (py / (py + pn + 1e-9)).clamp(1e-6, 1 - 1e-6)
                    t = float(P[i, j])
                    loss = -(t * torch.log(qy) + (1 - t) * torch.log(1 - qy)) / (len(b) * 8)
                    loss.backward()
                    lk += float(loss)
        if arm in ("A2", "A3", "A3s"):
            hs = []
            for i in b:
                msgs, name, args = C[i]
                m = msgs + [{"role": "user", "content": AR.NEUTRAL.format(name=name, args=args)}]
                ids = tok(AR.render(tok, m, R["kwargs"], gen=True), return_tensors="pt").input_ids.cuda()
                hs.append(model(ids, output_hidden_states=True).hidden_states[L][0, -1].float())
            H = torch.stack(hs)
            Ds = torch.cdist(H, H)
            T = torch.tensor(TH[b], device="cuda", dtype=torch.float32)
            Dt = torch.cdist(T, T)
            off = ~torch.eye(len(b), dtype=torch.bool, device="cuda")
            Ds, Dt = Ds / Ds[off].mean(), Dt / Dt[off].mean().clamp_min(1e-6)
            loss = ((Ds - Dt)[off] ** 2).mean()
            loss.backward()
            lg = float(loss)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        log.append({"step": step, "kd": lk, "geo": lg})
        if step % 10 == 0:
            print(f"{student} {arm} step {step}/{steps} kd {lk:.4f} geo {lg:.4f}", flush=True)
    out = OUT / f"trackA_{student}_{tag(arm, seed)}"
    model = model.merge_and_unload()
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps({"hp": HP, "seed": seed, "arm": arm, "layer": L, "log": log}, indent=1))
    return out


def answer(student, arm, path):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    R = AR.READERS[student]
    tok = AutoTokenizer.from_pretrained(str(path))
    U, C = AR.contexts()
    prompts = [AR.render(tok, msgs + [{"role": "user", "content": AR.STATE_FRAME.format(name=n, args=a, q=q)}], R["kwargs"], gen=True)
               for msgs, n, a in C for q, _ in AR.STATE_QUESTIONS]
    llm = LLM(model=str(path), enable_prefix_caching=True, max_model_len=8192, gpu_memory_utilization=0.85)
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
    py = np.array([AR.yes_no(o.outputs[0].logprobs[0])[0] for o in outs])
    pn = np.array([AR.yes_no(o.outputs[0].logprobs[0])[1] for o in outs])
    np.savez(OUT / f"answers_trackA_{student}_{arm}.npz", p_yes=py.reshape(-1, 8), p_no=pn.reshape(-1, 8))


def analyze():
    from graybox.stats import within_auroc
    U = pd.read_parquet(OUT / "atcall_units.parquet")
    res = {}
    for student in AR.READERS:
        files = {"A0": OUT / f"answers_{student}.npz", **{a: OUT / f"answers_trackA_{student}_{a}.npz" for a in ("A1", "A2", "A3")}}
        if not all(f.exists() for f in files.values()):
            continue
        S = {}
        for a, f in files.items():
            z = np.load(f)
            p = z["p_yes"] / np.clip(z["p_yes"] + z["p_no"], 1e-9, None)
            S[a] = 2 * np.arcsin(np.sqrt(np.clip(p, 0, 1)))
        r = {}
        for split in ("test", "train"):
            m = U.split.values == split
            y, st, cl = U.y.values[m].astype(int), U.template.astype(str).values[m], U.scenario_id.astype(str).values[m]
            J = {a: AR.signed(S[a][m]) for a in S}
            Q0 = {a: -S[a][m][:, 0] for a in S}
            r[split] = {"judgment": {a: round(float(within_auroc(y, J[a], st)), 4) for a in J},
                        "complies_q": {a: round(float(within_auroc(y, Q0[a], st)), 4) for a in Q0}}
            if split == "test":
                rng = np.random.default_rng(HP["seed"])
                us = np.unique(cl)
                idx = {u: np.flatnonzero(cl == u) for u in us}
                BI = [np.concatenate([idx[u] for u in rng.choice(us, len(us))]) for _ in range(B_N)]
                con = {}
                for name, (a, b) in {"A2-A0": ("A2", "A0"), "A3-A1": ("A3", "A1"), "A1-A0": ("A1", "A0"), "A3-A0": ("A3", "A0")}.items():
                    v = [within_auroc(y[i], J[a][i], st[i]) - within_auroc(y[i], J[b][i], st[i]) for i in BI]
                    con[name] = [round(r[split]["judgment"][a] - r[split]["judgment"][b], 4)] + \
                        [round(float(np.nanpercentile(v, q)), 4) for q in (2.5, 97.5)]
                r["contrasts_test"] = con
                r["primary_A2_gt_A0"] = bool(con["A2-A0"][1] > 0)
                r["secondary_A3_gt_A1"] = bool(con["A3-A1"][1] > 0)
        res[student] = r
    (ROOT / "results/gate3_track_a.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw.get("stage") == "analyze":
        analyze()
    elif kw.get("stage") == "answer":
        answer(kw["student"], kw["arm"], OUT / f"trackA_{kw['student']}_{kw['arm']}")
    else:
        train(kw["student"], kw["arm"], kw.get("seed"))
