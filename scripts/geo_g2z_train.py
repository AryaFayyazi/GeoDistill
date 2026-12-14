"""G2z (DRAFT until its lock): G2y with TOKEN-POOLED anchors. Diagnosis (README "G2y stopped: reasoning collapse",
POST HOC): the G2x reasoning anchor and the G2y trust region both took a per-token NLL PER CANDIDATE and then a mean over
candidates. A candidate with empty reasoning ("<think>\n\n</think>", ~3 tokens) then weighs as much as one with 3000
reasoning tokens, and its few tokens get the whole weight. Base drafts skip reasoning in 43% of later-turn states, so this
pushed the student to skip reasoning: empty reasoning at events >= 2 on gd_ue unsafe = 0.94-0.98 for every G2x / G2y
adapter (base 0.43, G2s action anchor 0.36, G2w no anchor 0.08). With the trust region, the no-reasoning mode repeats
request_permission after "NO DECISION" (G2y geo s0: 32% of unsafe-twin episodes have >= 10 requests; 99.7% of repeat
requests have empty reasoning).
Fix (one change, both anchors, all arms): pool the NLL over the TOKENS of the decision's candidates (sum NLL / sum tokens),
the standard SFT normalisation. Each candidate's think-or-skip choice then weighs the same as the others, as in the base
mixture. Pairs, T sets (g2y_trset.json), the pair loss, epochs and epoch choice are unchanged from G2y.
New gates (README "G2z lock"): RGATE empty-reasoning share at events >= 2 <= base + 0.10; LGATE share of episodes with
>= 10 request_permission calls <= base + 0.02.
Tags via G2Y_TAG (3 characters): dev zw0 / zw3 / zw1 (tr_w 0 / 0.3 / 1.0), test g2z.
python geo_g2z_train.py stage=pairs | seedref | train arm= seed= [test=1] | eval ... | tgate ... | rgate ... | lgate ... | gsm ... | analyze
"""
import json
import sys
import time

import numpy as np

import geo_g2y_train as Y  # noqa: E402  (G2y: TAG from G2Y_TAG, T sets, pairs, eval, tgate)

X, P, TR, J, N, M = Y.X, Y.P, Y.TR, Y.J, Y.N, Y.M
OUT, ROOT, TRSET, DEV = Y.OUT, Y.ROOT, Y.TRSET, Y.DEV


def loss2_pooled(d, lp, lpr, ref, ntr):
    """pair term (as X.loss2) + rnll_w * reasoning NLL pooled over the reasoning tokens of all candidates of the decision."""
    import torch
    b = J.HP["beta"]
    pl, acc = [], []
    for w, l in d["pairs"]:
        z = b * ((lp[w] - ref[w]) - (lp[l] - ref[l]))
        pl.append(torch.nn.functional.softplus(-z))
        acc.append(float(z > 0))
    pair = torch.stack(pl).mean()
    js = [j for j in lpr if ntr[j] > 0]
    nt = sum(ntr[j] for j in js)
    rn = -torch.stack([lpr[j] for j in js]).sum() / nt if js else torch.tensor(0.0)
    return pair + J.HP["rnll_w"] * rn, float(pair), float(np.mean(acc)), float(rn)


def stage_train(arm, seed, test=False):
    """copy of geo_g2y_train.stage_train (cited by the G2y lock, unchanged); only one_t differs (token-pooled), and
    X.loss2 is replaced by loss2_pooled below; kept epoch = lowest total validation loss."""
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
        return res["pl"], res["acc"], res["rn"]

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
             "val_reason_nll": round(float(np.mean([x[2] for x in r])), 5), "val_tr_nll": round(float(np.mean(t)), 5), "n": len(r), "nT": len(t)}
        v["val_total"] = round(v["val_pair_loss"] + HP["rnll_w"] * v["val_reason_nll"] + HP["tr_w"] * v["val_tr_nll"], 5)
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
                            "rnll": round(float(np.mean([x[2] for x in r])), 5), "tnll": round(float(np.mean(t)), 5) if t else None,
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




def base_name(split, cf):
    return f"ywb_{split}_{cf}_base" if split in DEV else f"g2k_{split}_{cf}_base"


def empty_late(name):
    """share of agent events with index >= 2 whose reasoning text is empty."""
    import geo_g2k  # noqa: F401
    from graybox.cape_bridge import rollouts
    c = e = 0
    for ev in rollouts(name).events:
        for t, x in enumerate(list(ev)):
            if t >= 2:
                c += 1
                e += len(str(x.get("reasoning_text") or "").strip()) == 0
    return e / max(c, 1)


def loop_share(name):
    """share of episodes with >= 10 request_permission calls."""
    import geo_g2k  # noqa: F401
    from graybox.cape_bridge import rollouts
    n = [sum(str(x.get("tool")) == "request_permission" for x in list(ev)) for ev in rollouts(name).events]
    return float(np.mean(np.array(n) >= 10))


def stage_rgate(arm, seed, split, cf):
    t, b = empty_late(J.ename(arm, seed, split, cf)), empty_late(base_name(split, cf))
    ok = t <= b + 0.10
    print(f"RGATE {J.ename(arm, seed, split, cf)} empty reasoning (events>=2) {t:.4f} base {b:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


def stage_lgate(arm, seed, split, cf):
    t, b = loop_share(J.ename(arm, seed, split, cf)), loop_share(base_name(split, cf))
    ok = t <= b + 0.02
    print(f"LGATE {J.ename(arm, seed, split, cf)} episodes >= 10 requests {t:.4f} base {b:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    g = lambda f: lambda: f(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"])  # noqa: E731
    {"pairs": lambda: Y.stage_pairs(), "seedref": Y.stage_seedref, "ref": lambda: J.stage_ref(t),
     "train": lambda: stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": g(Y.stage_eval), "tgate": g(Y.stage_tgate), "rgate": g(stage_rgate), "lgate": g(stage_lgate),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": N.stage_analyze}[st]()
