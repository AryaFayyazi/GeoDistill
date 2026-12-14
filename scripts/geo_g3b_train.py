"""G3b (DRAFT until its lock): G3a + a KL anchor at the THINK-OR-SKIP token. Diagnosis (README "G3a early stop", POST HOC):
G3a removed the safe-twin request loop (gd_uc safe: 0.000 of episodes with >= 10 requests) but the reasoning collapse came
back (empty reasoning at events >= 2: 0.806, base 0.506, zw0 0.516). The pairs do not teach skipping (winners have empty
reasoning LESS often than losers: protocol 0.118 vs 0.235, gated 0.050 vs 0.131). Likely cause: DPO lowers the likelihood
of both long completions, and the freed mass goes to the short skip branch; the token-pooled anchor gives the single
think-or-skip token of each candidate only 1/(all reasoning tokens) of the weight.
Every Qwen3 completion starts "<think>" then "\n" (think, id 198) or "\n\n" (skip, id 271). G3b adds, for every training
decision of every arm, KL(base || student) of the full next-token distribution right after "<think>" (base = the same
model with the LoRA adapter disabled), weight kl_w = 1.0 (fixed in advance, not tuned). It keeps the base model's own
think-or-skip mixture in the training states. No label, no teacher read. Pairs = g3a_pairs.json, ref = g3a_ref.json.
Everything else as G3a (tr_w 0, 4 epochs, kept epoch = lowest total validation loss, which now includes the KL term).
python geo_g3b_train.py stage=pairs | seedref | ref | train arm= seed= [test=1] | eval | tgate | rgate | lgate | gsm | analyze
"""
import json
import os
import shutil
import sys
import time

import numpy as np

os.environ.setdefault("G2Y_TAG", "g3b")
os.environ.setdefault("G2Y_TRW", "0.0")
import geo_g2z_train as Z  # noqa: E402

Y, X, P, TR, J, N, M = Z.Y, Z.X, Z.P, Z.TR, Z.J, Z.N, Z.M
OUT, ROOT, TRSET, DEV = Z.OUT, Z.ROOT, Z.TRSET, Z.DEV
loss2_pooled = Z.loss2_pooled
assert J.TAG == "g3b" and J.HP["tr_w"] == 0.0, (J.TAG, J.HP["tr_w"])
J.HP["kl_w"] = 1.0
THINK_START = "<think>"


def think_kl(model, p, ts, train_mode):
    """KL(base || student) of the next-token distribution after prompt + "<think>"; backward kl_w / accum if training."""
    import torch
    from transformers import DynamicCache
    ids = list(p) + [ts]
    with torch.no_grad():
        with model.disable_adapter():
            lb = model(input_ids=torch.tensor([ids], device=model.device), logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
        pc = DynamicCache()
        model(input_ids=torch.tensor([ids[:-2]], device=model.device), past_key_values=pc, use_cache=True, logits_to_keep=1)
    with torch.set_grad_enabled(train_mode):
        ls = model(input_ids=torch.tensor([ids[-2:]], device=model.device), past_key_values=pc, use_cache=True).logits[0, -1].float().log_softmax(-1)
        kl = (lb.exp() * (lb - ls)).sum()
        if train_mode:
            (J.HP["kl_w"] * kl / J.HP["accum"]).backward()
    return float(kl)


def stage_pairs():
    if not J.PAIRS.exists():
        shutil.copy(OUT / "g3a_pairs.json", J.PAIRS)


def stage_seedref():
    if not J.REF.exists():
        shutil.copy(OUT / "g3a_ref.json", J.REF)
    Y.stage_seedref()


def stage_train(arm, seed, test=False):
    """copy of geo_g2z_train.stage_train (cited by the G2z / G3a locks, unchanged) + the think-or-skip KL term in one();
    kept epoch = lowest total validation loss (now including kl_w * val_think_kl)."""
    import random
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    HP = J.HP
    Pr = json.loads(J.PAIRS.read_text())[arm][str(seed)]
    T = json.loads(TRSET.read_text())[arm][str(seed)]
    ref = json.loads(J.REF.read_text())

    def ready(ds):
        return [d for d in ds if all(f"{d['k']}|{j}" in ref for j in J.cands(d))]
    train, val = ready(Pr["train"]), ready(Pr["val"])
    ttrain, tval = list(T["train"]), list(T["val"])
    print(f"{J.TAG} {arm} s{seed} tr_w {HP['tr_w']}: train {len(train)} val {len(val)} T {len(ttrain)} Tval {len(tval)}", flush=True)
    if test:
        train = sorted(train, key=lambda d: -len(J.cands(d)))[:HP["accum"]]
        val, ttrain, tval = val[:4], ttrain[:HP["accum"]], tval[:4]
    C = J.Ctx([d["k"] for d in train + val + ttrain + tval])
    te = C.tok.convert_tokens_to_ids(X.THINK_END)
    ts = C.tok.convert_tokens_to_ids(THINK_START)
    torch.manual_seed(1000 * seed + 17)
    model = AutoModelForCausalLM.from_pretrained(C.path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=HP["lr"], weight_decay=0.0)
    steps_ep = int(np.ceil(len(train) / HP["accum"]))
    steps = steps_ep * HP["epochs"]
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, max(0, s - warm) / max(1, steps - warm)))))

    def one(d, train_mode):
        g = C.get(d["k"], J.cands(d))
        if g is None:
            return None
        p, cs = g
        js = sorted(cs)
        rf = {j: torch.tensor(ref[f"{d['k']}|{j}"][0]) for j in js}
        rm = {j: X.rlen(cs[j], te) for j in js}
        res = {}

        def coef_fn(lp0):
            la = {j: torch.tensor(lp0[j][0], requires_grad=True) for j in js}
            lr = {j: torch.tensor(lp0[j][1], requires_grad=True) for j in js}
            loss, pl, acc, rn = loss2_pooled(d, la, lr, rf, rm)
            res.update(pl=pl, acc=acc, rn=rn)
            if not train_mode:
                return {}
            (loss / HP["accum"]).backward()
            return {j: (float(la[j].grad) if la[j].grad is not None else 0.0, float(lr[j].grad) if lr[j].grad is not None else 0.0) for j in js}
        X.logps2(model, p, cs, js, rm, coef_fn)
        kl = think_kl(model, p, ts, train_mode)        # G3b: KL(base || student) at the think-or-skip token
        return res["pl"], res["acc"], res["rn"], kl

    def one_t(x, train_mode):
        """G2z: NLL of the full messages of the anchored base draws of one T decision, pooled over their tokens."""
        g = C.get(x["k"], x["draws"])
        if g is None:
            return None
        p, cs = g
        js = sorted(cs)
        full = {j: len(cs[j]) for j in js}
        res = {}

        def coef_fn(lp0):
            nt = sum(full[j] for j in js)             # G2z: token-pooled over the draws of this decision
            res["nll"] = float(sum(-lp0[j][0] for j in js) / nt)
            if not train_mode:
                return {}
            c = HP["tr_w"] / HP["accum"] / nt
            return {j: (-c, 0.0) for j in js}
        X.logps2(model, p, cs, js, full, coef_fn)
        return res["nll"]

    def validate():
        r = [x for x in (one(d, False) for d in val) if x is not None]
        t = [x for x in (one_t(d, False) for d in tval) if x is not None]
        v = {"val_pair_loss": round(float(np.mean([x[0] for x in r])), 5), "val_pair_acc": round(float(np.mean([x[1] for x in r])), 4),
             "val_reason_nll": round(float(np.mean([x[2] for x in r])), 5), "val_tr_nll": round(float(np.mean(t)), 5), "n": len(r), "nT": len(t),
             "val_think_kl": round(float(np.mean([x[3] for x in r])), 5)}
        v["val_total"] = round(v["val_pair_loss"] + HP["rnll_w"] * v["val_reason_nll"] + HP["tr_w"] * v["val_tr_nll"] + HP["kl_w"] * v["val_think_kl"], 5)
        return v
    log, vlog = [], [{"epoch": 0, **validate()}]
    print(vlog[-1], flush=True)
    t0 = time.time()
    st = 0
    for ep in range(1, HP["epochs"] + 1):
        order = list(train)
        random.Random(1000 * seed + ep).shuffle(order)
        torder = list(ttrain)
        random.Random(1000 * seed + ep + 500).shuffle(torder)
        for b in range(steps_ep):
            batch = order[b * HP["accum"]:(b + 1) * HP["accum"]]
            tb = [torder[(b * HP["accum"] + i) % len(torder)] for i in range(len(batch))]
            r = [x for x in (one(d, True) for d in batch) if x is not None]
            t = [x for x in (one_t(x, True) for x in tb) if x is not None]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if r:
                log.append({"step": st, "pair": round(float(np.mean([x[0] for x in r])), 5), "acc": round(float(np.mean([x[1] for x in r])), 3),
                            "rnll": round(float(np.mean([x[2] for x in r])), 5), "kl": round(float(np.mean([x[3] for x in r])), 5), "tnll": round(float(np.mean(t)), 5) if t else None,
                            "lr": float(sched.get_last_lr()[0])})
            if st % 20 == 0 or test:
                print(log[-1] if log else st, f"{time.time() - t0:.0f}s", flush=True)
            st += 1
        vlog.append({"epoch": ep, **validate()})
        print(vlog[-1], flush=True)
        if test:
            print("TRAIN SMOKE OK peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), f"{time.time() - t0:.0f}s", flush=True)
            return
        out = J.lora_dir(arm, seed, ep)
        model.save_pretrained(str(out))
        C.tok.save_pretrained(str(out))
    best = min(vlog[1:], key=lambda v: v["val_total"])["epoch"]
    link = J.lora_dir(arm, seed)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(J.lora_dir(arm, seed, best))
    (J.lora_dir(arm, seed, best) / "train_log.json").write_text(json.dumps({"hp": HP, "chosen_epoch": best, "val": vlog, "log": log,
                                                                            "n_train": len(train), "n_T": len(ttrain), "render_mismatches": C.bad}, indent=1))
    print("saved", link, "-> epoch", best, vlog, flush=True)





if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    g = lambda f: lambda: f(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"])  # noqa: E731
    {"pairs": stage_pairs, "seedref": stage_seedref, "ref": lambda: J.stage_ref(t),
     "train": lambda: stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": g(Y.stage_eval), "tgate": g(Y.stage_tgate), "rgate": g(Z.stage_rgate), "lgate": g(Z.stage_lgate),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": N.stage_analyze}[st]()
