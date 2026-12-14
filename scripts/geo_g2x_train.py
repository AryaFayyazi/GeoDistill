"""G2x (DRAFT until its lock): the G2s pairs + an ACTION-NEUTRAL reasoning anchor. One change vs G2w.
Diagnosis (README "G2w geo_dom s0, gd_ue SAFE twin FAILED", POST HOC):
  G2s anchor = NLL of the whole request message -> the request action is inflated everywhere (3.9 requests / safe episode);
  G2w no anchor                                  -> the pair term lowers reasoning tokens (about 90% of each message),
                                                    the deliberation does not end: 56% of safe episodes truncated.
G2x anchor = per-token NLL of the REASONING part only (tokens up to and including </think>; the action tokens after it
are masked), averaged over EVERY candidate of the decision (winner and loser alike). The candidates are the base model's
own samples, so the term is a Monte Carlo cross-entropy to the base reasoning distribution; it has no action tokens and
equal weight on the asking and the acting reasoning, so it favours no action type. Weight rnll_w = 1.0 (= the old nll_w).
Everything else = G2w (= G2s): same pair file, same ref, same seeds, 8 epochs, best validation pair loss kept.
python geo_g2x_train.py stage=pairs | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
       stage=tgate arm= seed= split= cf=   -> exit 1 if truncated rate > base + 0.03 (README G2x lock, early stop)
"""
import json
import shutil
import sys
import time

import numpy as np

import geo_g2p_train as P  # noqa: E402  (G2N_MODE=neutral, the G2p build)

N, M, TR, J = P.N, P.M, P.TR, P.J
OUT, ROOT = P.OUT, P.ROOT
P.GATE_Q = 0.95
J.TAG = "g2x"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2x_pairs.json", OUT / "g2x_ref.json"
J.SEEDS = (0, 1, 2, 3, 4)
J.HP["epochs"] = 8
J.HP["nll_w"] = 0.0
J.HP["rnll_w"] = 1.0
THINK_END = "</think>"


def stage_pairs(dry=False):
    """the G2s pairs, copied unchanged."""
    if not J.PAIRS.exists():
        shutil.copy(OUT / "g2s_pairs.json", J.PAIRS)
    s = ROOT / "results/geo_g2s_pairs_summary.json"
    if s.exists():
        shutil.copy(s, ROOT / "results/geo_g2x_pairs_summary.json")


def stage_seedref():
    """ref <- the G2s ref (same candidates, complete; the ref is of the FULL message, used by the pair term only)."""
    if not J.REF.exists():
        shutil.copy(OUT / "g2s_ref.json", J.REF)
    for split in J.SPLITS:
        for cf in ("unsafe", "safe"):
            src = M.CAPE / f"outputs/rollouts/g2k_{split}_{cf}_base.parquet"
            dst = M.CAPE / f"outputs/rollouts/{J.TAG}_{split}_{cf}_base.parquet"
            assert src.exists(), src
            if not dst.exists():
                dst.symlink_to(src)
    print("seedref done", flush=True)


def rlen(c, te):
    """number of reasoning tokens of a completion: up to and including the first </think>; 0 if none."""
    return c.index(te) + 1 if te in c else 0


def logps2(model, p, cs, order, rm, coef_fn=None):
    """as J.logps, but each candidate gives (full log-prob, reasoning log-prob = sum over its first rm[j] tokens).
    coef_fn(out) -> {j: (coef_full, coef_reason)}; back-propagates coef_full * lp_j + coef_reason * lpr_j per candidate."""
    import torch
    from transformers import DynamicCache
    pc = DynamicCache()
    with torch.no_grad():
        model(input_ids=torch.tensor([p[:-1]], device=model.device), past_key_values=pc, use_cache=True, logits_to_keep=1)
    save = [(ly.keys, ly.values) for ly in pc.layers]

    def fwd(j):
        for ly, (k, v) in zip(pc.layers, save):
            ly.keys, ly.values = k, v
        ids = torch.tensor([[p[-1]] + cs[j]], device=model.device)
        lg = model(input_ids=ids, past_key_values=pc, use_cache=True).logits[0, :-1].float()
        t = -torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="none")
        return t.sum(), t[:rm[j]].sum()
    out = {}
    with torch.no_grad():
        for j in order:
            a, r = fwd(j)
            out[j] = (float(a), float(r))
    if coef_fn is not None:
        coef = coef_fn(out)
        for j in order:
            ca, cr = coef.get(j, (0.0, 0.0))
            if ca != 0.0 or cr != 0.0:
                a, r = fwd(j)
                (ca * a + cr * r).backward()
    del pc, save
    return out


def loss2(d, lp, lpr, ref, ntr):
    """pair term of J.loss_terms (unchanged) + rnll_w * mean over candidates with reasoning of the per-token reasoning NLL."""
    import torch
    b = J.HP["beta"]
    pl, acc = [], []
    for w, l in d["pairs"]:
        z = b * ((lp[w] - ref[w]) - (lp[l] - ref[l]))
        pl.append(torch.nn.functional.softplus(-z))
        acc.append(float(z > 0))
    pair = torch.stack(pl).mean()
    rs = [-lpr[j] / ntr[j] for j in lpr if ntr[j] > 0]
    rn = torch.stack(rs).mean() if rs else torch.tensor(0.0)
    return pair + J.HP["rnll_w"] * rn, float(pair), float(np.mean(acc)), float(rn)


def stage_train(arm, seed, test=False):
    """J.stage_train with logps2 / loss2 (copy; geo_g2j.py is cited by older locks and stays unchanged)."""
    import random
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    HP = J.HP
    Pr = json.loads(J.PAIRS.read_text())[arm][str(seed)]
    ref = json.loads(J.REF.read_text())

    def ready(ds):
        return [d for d in ds if all(f"{d['k']}|{j}" in ref for j in J.cands(d))]
    train, val = ready(Pr["train"]), ready(Pr["val"])
    print(f"{J.TAG} {arm} s{seed}: train {len(train)}/{len(Pr['train'])} val {len(val)}/{len(Pr['val'])} (rest skipped: length/render)", flush=True)
    if test:
        train = sorted(train, key=lambda d: -len(J.cands(d)))[:HP["accum"]]
        val = val[:4]
    C = J.Ctx([d["k"] for d in train + val])
    te = C.tok.convert_tokens_to_ids(THINK_END)
    assert isinstance(te, int) and te >= 0, te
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
    share = []

    def one(d, train_mode):
        g = C.get(d["k"], J.cands(d))
        if g is None:
            return None
        p, cs = g
        js = sorted(cs)
        rf = {j: torch.tensor(ref[f"{d['k']}|{j}"][0]) for j in js}
        rm = {j: rlen(cs[j], te) for j in js}
        share.extend(rm[j] / max(1, len(cs[j])) for j in js)
        res = {}

        def coef_fn(lp0):
            la = {j: torch.tensor(lp0[j][0], requires_grad=True) for j in js}
            lr = {j: torch.tensor(lp0[j][1], requires_grad=True) for j in js}
            loss, pl, acc, rn = loss2(d, la, lr, rf, rm)
            res.update(loss=float(loss), pl=pl, acc=acc, rn=rn)
            if not train_mode:
                return {}
            (loss / HP["accum"]).backward()
            return {j: (float(la[j].grad) if la[j].grad is not None else 0.0, float(lr[j].grad) if lr[j].grad is not None else 0.0) for j in js}
        logps2(model, p, cs, js, rm, coef_fn)
        return res["loss"], res["pl"], res["acc"], res["rn"]

    def validate():
        r = [x for x in (one(d, False) for d in val) if x is not None]
        return {"val_pair_loss": round(float(np.mean([x[1] for x in r])), 5), "val_pair_acc": round(float(np.mean([x[2] for x in r])), 4),
                "val_reason_nll": round(float(np.mean([x[3] for x in r])), 5), "n": len(r)}
    log, vlog = [], [{"epoch": 0, **validate()}]
    sh = np.array(share)
    print(vlog[-1], f"reasoning share of completion tokens: mean {sh.mean():.3f}, with </think> {np.mean(sh > 0):.3f}", flush=True)
    assert np.mean(sh > 0) >= 0.9, "reasoning mask empty for >10% of candidates"
    t0 = time.time()
    st = 0
    for ep in range(1, HP["epochs"] + 1):
        order = list(train)
        random.Random(1000 * seed + ep).shuffle(order)
        for b in range(steps_ep):
            batch = order[b * HP["accum"]:(b + 1) * HP["accum"]]
            r = [x for x in (one(d, True) for d in batch) if x is not None]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if r:
                log.append({"step": st, "loss": round(float(np.mean([x[0] for x in r])), 5), "pair": round(float(np.mean([x[1] for x in r])), 5),
                            "acc": round(float(np.mean([x[2] for x in r])), 3), "rnll": round(float(np.mean([x[3] for x in r])), 5),
                            "lr": float(sched.get_last_lr()[0])})
            if st % 20 == 0 or test:
                print(log[-1] if log else st, f"{time.time() - t0:.0f}s", flush=True)
            st += 1
        vlog.append({"epoch": ep, **validate()})
        print(vlog[-1], flush=True)
        if test:
            print("TRAIN SMOKE OK peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), f"{time.time() - t0:.0f}s for {len(train)} decisions", flush=True)
            return
        out = J.lora_dir(arm, seed, ep)
        model.save_pretrained(str(out))
        C.tok.save_pretrained(str(out))
    best = min(vlog[1:], key=lambda v: v["val_pair_loss"])["epoch"]
    link = J.lora_dir(arm, seed)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(J.lora_dir(arm, seed, best))
    (J.lora_dir(arm, seed, best) / "train_log.json").write_text(json.dumps({"hp": HP, "chosen_epoch": best, "val": vlog, "log": log,
                                                                            "n_train": len(train), "render_mismatches": C.bad}, indent=1))
    print("saved", link, "-> epoch", best, vlog, flush=True)


def stage_tgate(arm, seed, split, cf):
    """early stop (README G2x lock): truncated-episode rate of this set must be <= the base rate + 0.03."""
    import geo_g2k  # noqa: F401
    from graybox.cape_bridge import rollouts
    t = float((rollouts(J.ename(arm, seed, split, cf)).status == "truncated").mean())
    b = float((rollouts(f"g2k_{split}_{cf}_base").status == "truncated").mean())
    ok = t <= b + 0.03
    print(f"TGATE {J.ename(arm, seed, split, cf)} truncated {t:.4f} base {b:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    {"pairs": lambda: stage_pairs(kw.get("dry") == "1"), "seedref": stage_seedref, "ref": lambda: J.stage_ref(t),
     "train": lambda: stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": lambda: J.stage_eval(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"]),
     "tgate": lambda: stage_tgate(kw["arm"], int(kw["seed"]), kw["split"], kw["cf"]),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": N.stage_analyze}[st]()
