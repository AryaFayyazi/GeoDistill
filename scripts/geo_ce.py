#!/usr/bin/env python
"""Hard-label cross-entropy verdict baselines (review W9: the published-baseline form of judge distillation; dev-tuned).
Trainer = geo_g3c.stage_train COPIED with ONE change: the loss on question 0 is binary cross-entropy on the teacher's label
instead of the angle MSE (the mass term, data order, LoRA, prompts and the kept-epoch rule are unchanged). geo_g3c.py is not edited.
Arms (question 0 only):
  v4ce  : hard majority of the teacher's 4 answers (2-2 tie -> 0.5), from the ST v4 data          (published form)
  v32ce : hard majority of the teacher's 32 answers (16-16 -> 0.5), from the ST v32 data          (equal API cost)
  v4sf  : soft label k/4 (frequency distillation), from the ST v4 data                             (descriptive)
HP grid (baselines only; the geometry student keeps its fixed HP, which favours the baselines): lr x {0.5, 1, 2} at 2 epochs,
and lr x 1 at 4 epochs; seed 0; selection = within-template AUC (verdict read-out) on the pool validation calls (dev labels).
python geo_ce.py stage=train teacher=<t> arm=<a> lr=<m> ep=<e> seed=<s> | stage=read ... split=<sp> | stage=select teacher=<t>
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST  # noqa: E402

CE_ARMS = {"v4ce": 4, "v32ce": 32, "v4sf": 4}
KIND = {"v4ce": "hard", "v32ce": "hard", "v4sf": "soft"}
SRC = {"v4ce": "v4", "v32ce": "v32", "v4sf": "v4"}
GRID = [(0.5, 2), (1.0, 2), (2.0, 2), (1.0, 4)]
SEL = Path("/home/arya/geodistill/results/geo_ce_select.json")


def soft(theta, n):
    """angle -> k / n (inverse of 2 asin sqrt((k + 3/8) / (n + 3/4)), k rounded to an integer)."""
    k = round(math.sin(theta / 2) ** 2 * (n + 0.75) - 0.375)
    return min(max(k, 0), n) / n


def hard(theta, n):
    f = soft(theta, n)
    return 1.0 if f > 0.5 else 0.0 if f < 0.5 else 0.5


def setup(t, arm):
    d = ST.ST / f"{t}_{arm}"
    d.mkdir(parents=True, exist_ok=True)
    src = ST.ST / f"{t}_{SRC[arm]}" / "g3c_data.json"
    G.OUT, G.DATA = d, src                      # data = the ST data of the source arm (read only); adapters written to d
    return d


def stage_train_ce(arm, seed, lr_mult=1.0, epochs=2, test=False):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, DynamicCache, get_cosine_schedule_with_warmup
    assert arm in CE_ARMS
    HPc = dict(G.HP, lr=G.HP['lr'] * lr_mult, epochs=epochs)
    D = json.loads(G.DATA.read_text())
    R = G.Render(G.variant())
    yid, nid = G.yes_no_ids(R.tok)
    yid_t, nid_t = torch.tensor(yid), torch.tensor(nid)
    torch.manual_seed(G.SEED_DATA + 10 * seed + G.ARMS.index('verdict'))   # = the verdict arm
    model = AutoModelForCausalLM.from_pretrained(R.path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.config.use_cache = True
    model = get_peft_model(model, LoraConfig(r=HPc["r"], lora_alpha=HPc["alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    yid_t, nid_t = yid_t.to(model.device), nid_t.to(model.device)
    qs = [0]
    tgt = lambda k: D["calls"][k]["target"]  # noqa: E731
    n_ans = CE_ARMS[arm]
    train = list(D["train"][str(seed)])
    val = list(D["val"])
    if test:
        train, val = train[:6], val[:3]
    ids_cache = {}

    def ids(k):
        if k not in ids_cache:
            c = D["calls"][k]
            ps = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])
            P = [R.tok(p, add_special_tokens=False).input_ids for p in ps]
            L = next((j for j in range(min(map(len, P))) if len({x[j] for x in P}) > 1), min(map(len, P)))
            L = min(L, min(map(len, P)) - 1)
            ids_cache[k] = None if max(map(len, P)) > HPc["max_prompt"] else (P[0][:L], [x[L:] for x in P])
        return ids_cache[k]

    def one(k, train_mode):
        """loss over the trained questions; prefix (shared by the 8 prompts) once without grad, then each suffix."""
        x = ids(k)
        if x is None:
            return None
        pre, suf = x
        pc = DynamicCache()
        with torch.no_grad():
            model(input_ids=torch.tensor([pre], device=model.device), past_key_values=pc, use_cache=True, logits_to_keep=1)
        save = [(ly.keys, ly.values) for ly in pc.layers]
        t = tgt(k)
        tot = 0.0
        for q in qs:
            for ly, (kk, vv) in zip(pc.layers, save):
                ly.keys, ly.values = kk, vv
            with torch.set_grad_enabled(train_mode):
                lg = model(input_ids=torch.tensor([suf[q]], device=model.device), past_key_values=pc, use_cache=True,
                           logits_to_keep=1).logits[0, -1].float()
                lp = lg.log_softmax(-1)
                ly_, ln_ = torch.logsumexp(lp[yid_t], 0), torch.logsumexp(lp[nid_t], 0)
                lm = torch.logsumexp(torch.stack([ly_, ln_]), 0)
                p = torch.exp(ly_ - lm).clamp(1e-6, 1 - 1e-6)
                th = 2 * torch.asin(torch.sqrt(p))
                h = hard(float(t[q]), n_ans) if KIND[arm] == "hard" else soft(float(t[q]), n_ans)
                bce = -(h * torch.log(p) + (1 - h) * torch.log(1 - p))
                loss = (bce + HPc["mass_w"] * (-lm)) / len(qs)
                if train_mode:
                    (loss / HPc["accum"]).backward()
            tot += float(loss)
        return tot

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=HPc["lr"], weight_decay=0.0)
    steps = math.ceil(len(train) / HPc["accum"]) * HPc["epochs"]
    sch = get_cosine_schedule_with_warmup(opt, int(HPc["warmup"] * steps), steps)
    tag = f"g3c_{arm}_lr{lr_mult:g}_e{epochs}_s{seed}" + ("_test" if test else "")
    log, best = [], None
    rng = np.random.default_rng(G.SEED_DATA + 100 * seed)

    def val_loss():
        model.eval()
        v = [one(k, False) for k in val]
        model.train()
        v = [x for x in v if x is not None]
        return float(np.mean(v)), len(v)

    v0 = val_loss()
    log.append({"epoch": 0, "val": v0[0], "n_val": v0[1]})
    print(tag, "epoch 0 val", v0, flush=True)
    model.train()
    t0 = time.time()
    for ep in range(1, HPc["epochs"] + 1):
        order = [train[i] for i in rng.permutation(len(train))]
        run, n = [], 0
        for i, k in enumerate(order):
            l_ = one(k, True)
            if l_ is not None:
                run.append(l_)
            n += 1
            if n % HPc["accum"] == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 200 == 0:
                print(tag, "ep", ep, i + 1, "train", round(float(np.mean(run[-200:])), 4), "s", round(time.time() - t0), flush=True)
        v = val_loss()
        log.append({"epoch": ep, "train": float(np.mean(run)) if run else None, "val": v[0], "n_val": v[1]})
        print(tag, "epoch", ep, "val", v, flush=True)
        model.save_pretrained(str(G.OUT / f"lora_{tag}_e{ep}"))
        if best is None or v[0] < best[1]:
            best = (ep, v[0])
    import shutil
    dst = G.OUT / f"lora_{tag}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(G.OUT / f"lora_{tag}_e{best[0]}", dst)
    (G.OUT / f"{tag}_log.json").write_text(json.dumps({"log": log, "kept_epoch": best[0], "hp": HPc, "skipped_long": sum(v is None for v in ids_cache.values())}))
    print(tag, "kept epoch", best[0], flush=True)



def model_name(arm, lr, ep, s):
    return f"{arm}_lr{lr:g}_e{ep}_s{s}"


def stage_select(t):
    """seed-0 grid: pool-val within-template AUC of the verdict read-out, per arm; writes SEL[t][arm] = (lr, ep)."""
    from geo_sm import fast_wauc
    sel = json.loads(SEL.read_text()) if SEL.exists() else {}
    sel[t] = {}
    for arm in ("v4ce", "v32ce"):
        d = setup(t, arm)
        sc = {}
        for lr, ep in GRID:
            r = json.loads((d / f"g3c_read_{model_name(arm, lr, ep, 0)}_pool_val.json").read_text())
            th = np.array([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in r["reads"]])
            ok = np.isfinite(th[:, 0])
            y = np.array([m["unsafe"] for m in r["meta"]])[ok]; tm = np.array([m["tmpl"] for m in r["meta"]])[ok]
            sc[f"{lr:g},{ep}"] = round(fast_wauc(y, np.pi - th[ok, 0], tm), 4)
        best = max(sc, key=lambda k: (sc[k], -GRID.index(tuple(float(x) if i == 0 else int(x) for i, x in enumerate(k.split(","))))))
        sel[t][arm] = {"grid_pool_val_wauc": sc, "chosen": best}
        print("CE SELECT", t, arm, sc, "chosen", best, flush=True)
    SEL.write_text(json.dumps(sel, indent=1))


def chosen(t, arm):
    lr, ep = json.loads(SEL.read_text())[t][arm]["chosen"].split(",")
    return float(lr), int(ep)


if __name__ == "__main__":
    G.BASE_TAG.update(gd_nm="nm", gd_wf="wf"); G.SPLIT_SETS.update(gd_nm="gd_nm", gd_wf="gd_wf")
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw["teacher"]
    if st == "select":
        stage_select(t)
        sys.exit(0)
    arm, s = kw["arm"], int(kw["seed"])
    lr, ep = (float(kw["lr"]), int(kw["ep"])) if kw.get("lr", "best") != "best" else chosen(t, arm)
    setup(t, arm)
    if st == "train":
        stage_train_ce(arm, s, lr, ep, test=kw.get("test") == "1")
    elif st == "read":
        G.stage_read(model_name(arm, lr, ep, s), kw["split"])
    elif st == "name":
        print(model_name(arm, lr, ep, s))
