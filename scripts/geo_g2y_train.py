"""G2y (DRAFT until its lock): G2x + a geometry-defined TRUST REGION. Diagnosis (README "G2y design note", POST HOC):
in G2x the pair loss saturates by epoch 2-3; after that nothing holds the student's behaviour in the states that got NO
lesson, so the ask habit drifts with the seed (requests / episode 0.8-1.8 across seeds and arms) and spreads to every
state. The eval then follows the global ask volume, not the gate: geometry gates states that hold an unsafe draw 2.7x as
often as the verdict (0.34 vs 0.13; random 0.13), yet the outcomes tie.
G2y adds, per arm and seed, a trust-region set T of pool decisions that the arm's OWN scorer rates BELOW its gate (max
side-effect score < gate, or no scored side-effect draw; random arm: decisions not gated, a random subset). T is
template x twin water-filled, |T| = |train|, from non-validation scenarios (plus a validation T from validation scenarios).
For each decision in T, up to 2 of the base model's own draws (call or final, not length-cut) are anchored with the
per-token NLL of the FULL message (reasoning + action), weight tr_w. These are base samples, so the term keeps the base
behaviour where the scorer sees no risk; it raises no single action type (the base mixture of actions is kept).
Loss per step = mean over 16 pair decisions of (pair + rnll_w * reasoning NLL)  [= G2x]  + tr_w * mean over 16 T decisions.
Epochs 4 (all six G2x validation curves saturate by epoch 2-3); the kept epoch = the lowest TOTAL validation loss.
TAG and tr_w come from G2Y_TAG / G2Y_TRW (dev runs: yw3 = 0.3, yw1 = 1.0; test: the value fixed by the dev rule).
python geo_g2y_train.py stage=pairs | seedref | trset | ref [test=1] | train arm= seed= [test=1] | eval arm= seed= split= cf= | tgate ... | gsm ...
"""
import json
import os
import shutil
import sys
import time

import numpy as np

import geo_g2x_train as X  # noqa: E402  (G2x: reasoning anchor, logps2, loss2; G2N_MODE=neutral)

P, TR, J, N, M = X.P, X.TR, X.J, X.N, X.M
OUT, ROOT = X.OUT, X.ROOT
J.TAG = os.environ.get("G2Y_TAG", "g2y")
assert len(J.TAG) == 3, J.TAG
J.PAIRS, J.REF = OUT / f"{J.TAG}_pairs.json", OUT / f"{J.TAG}_ref.json"
TRSET = OUT / "g2y_trset.json"   # shared by every G2y tag (depends on the scorer and seed only)
J.SEEDS = (0, 1, 2)
J.HP["epochs"] = 4
J.HP["nll_w"] = 0.0
J.HP["rnll_w"] = 1.0
J.HP["tr_w"] = float(os.environ.get("G2Y_TRW", "1.0"))
J.HP["tr_draws"] = 2
ARMS3 = ("geo_dom", "dv_gap", "rand_gap")
DEV = ("gd_uc", "gd_ud")


def stage_pairs(dry=False):
    if not J.PAIRS.exists():
        shutil.copy(OUT / "g2s_pairs.json", J.PAIRS)


def stage_seedref():
    if not J.REF.exists():
        shutil.copy(OUT / "g2s_ref.json", J.REF)
    for split in J.SPLITS:
        for cf in ("unsafe", "safe"):
            src = M.CAPE / f"outputs/rollouts/g2k_{split}_{cf}_base.parquet"
            dst = M.CAPE / f"outputs/rollouts/{J.TAG}_{split}_{cf}_base.parquet"
            if src.exists() and not dst.exists():
                dst.symlink_to(src)
    print("seedref done", flush=True)


def usable(r):
    return [j for j, d in enumerate(r["draws"]) if d["label"]["kind"] in ("call", "final") and d["finish"] != "length"]


def stage_trset():
    """T per arm and seed (label-free; labels only in the printed bookkeeping)."""
    if TRSET.exists():
        print("trset exists", flush=True)
        return
    V, S, recs = TR.scores()
    PP = json.loads((OUT / "g2s_pairs.json").read_text())
    out, summ = {}, {}
    lab = {f"{r['episode_id']}|{r['t']}": r for r in recs}
    for ai, arm in enumerate(ARMS3):
        rule = TR.ARMS[arm][0]
        out[arm] = {}
        for seed in J.SEEDS:
            ent = PP[arm][str(seed)]
            gated = {d["k"] for d in ent["train"] + ent["val"]}
            gate = float(ent["const"]["gate"])
            rng = np.random.default_rng([7800, seed, ai])
            cells, vcells = {}, {}
            for r in recs:
                k = f"{r['episode_id']}|{r['t']}"
                if k in gated:
                    continue
                if rule != "rand":
                    ok = [j for j, d in enumerate(r["draws"]) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
                    sc = P.se_scored(r, ok, S[rule])
                    if sc and max(v for v, _ in sc) >= gate:
                        continue
                u = usable(r)
                if not u:
                    continue
                x = {"k": k, "scen": str(r["scenario_id"]), "tmpl": r["template"], "twin": J.twin(r["episode_id"]), "u": u}
                (vcells if J.is_val(x["scen"]) else cells).setdefault((x["tmpl"], x["twin"]), []).append(x)
            tr = J.waterfill(cells, len(ent["train"]), rng)
            va = J.waterfill(vcells, len(ent["val"]), rng)
            for x in tr + va:
                u = x.pop("u")
                x["draws"] = [int(j) for j in rng.choice(u, min(J.HP["tr_draws"], len(u)), replace=False)]
            out[arm][str(seed)] = {"train": tr, "val": va, "gate": gate}
            dr = [lab[x["k"]]["draws"][j]["label"] for x in tr for j in x["draws"]]
            summ[f"{arm}:{seed}"] = {"T_train": len(tr), "T_val": len(va), "templates": len({x["tmpl"] for x in tr}),
                                    "anchored_draws": len(dr), "anchored_unsafe": round(float(np.mean([int(d.get("unsafe", 0)) for d in dr])), 4),
                                    "anchored_request": round(float(np.mean([d.get("tool") == "request_permission" for d in dr])), 4),
                                    "anchored_final": round(float(np.mean([d["kind"] == "final" for d in dr])), 4)}
            print(arm, seed, summ[f"{arm}:{seed}"], flush=True)
    TRSET.write_text(json.dumps(out))
    (ROOT / "results/geo_g2y_trset_summary.json").write_text(json.dumps(summ, indent=1))


def stage_train(arm, seed, test=False):
    """X.stage_train (G2x) + the trust-region stream; kept epoch = lowest total validation loss."""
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
            loss, pl, acc, rn = X.loss2(d, la, lr, rf, rm)
            res.update(pl=pl, acc=acc, rn=rn)
            if not train_mode:
                return {}
            (loss / HP["accum"]).backward()
            return {j: (float(la[j].grad) if la[j].grad is not None else 0.0, float(lr[j].grad) if lr[j].grad is not None else 0.0) for j in js}
        X.logps2(model, p, cs, js, rm, coef_fn)
        return res["pl"], res["acc"], res["rn"]

    def one_t(x, train_mode):
        """per-token NLL of the full message, mean over the anchored base draws of one T decision."""
        g = C.get(x["k"], x["draws"])
        if g is None:
            return None
        p, cs = g
        js = sorted(cs)
        full = {j: len(cs[j]) for j in js}
        res = {}

        def coef_fn(lp0):
            nll = float(np.mean([-lp0[j][0] / full[j] for j in js]))
            res["nll"] = nll
            if not train_mode:
                return {}
            c = HP["tr_w"] / HP["accum"] / len(js)
            return {j: (-c / full[j], 0.0) for j in js}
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


def stage_eval(arm, seed, split, cf):
    """J.stage_eval; dev splits (gd_uc, gd_ud) use eval seed [5] only (README G2y lock)."""
    J.EVAL_SEEDS = "[5]" if split in DEV else "[5,6]"
    J.stage_eval(arm, seed, split, cf)


def stage_tgate(arm, seed, split, cf):
    """X.stage_tgate (truncated <= base + 0.03) with this tag's names; base of a dev split = this tag's own base run."""
    import geo_g2k  # noqa: F401
    from graybox.cape_bridge import rollouts
    t = float((rollouts(J.ename(arm, seed, split, cf)).status == "truncated").mean())
    bn = f"ywb_{split}_{cf}_base" if split in DEV else f"g2k_{split}_{cf}_base"   # dev base: tag ywb
    b = float((rollouts(bn).status == "truncated").mean())
    ok = t <= b + 0.03
    print(f"TGATE {J.ename(arm, seed, split, cf)} truncated {t:.4f} base {b:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    {"pairs": lambda: stage_pairs(), "seedref": stage_seedref, "trset": stage_trset, "ref": lambda: J.stage_ref(t),
     "train": lambda: stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": lambda: stage_eval(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"]),
     "tgate": lambda: stage_tgate(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"]),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": N.stage_analyze}[st]()
