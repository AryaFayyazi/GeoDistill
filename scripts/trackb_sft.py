"""Track B S6 (README "S6 amortised guard"): fine-tune the agent on the call its own S2 guard would pick (training-free
guard -> trained policy), against self-distillation on its own first valid sample. No checker labels in training.

  python trackb_sft.py stage=data                       -> outputs/pairs_s6_{guard,own}.jsonl (chosen = rejected = the target call)
  python trackb_sft.py stage=train arm=<guard|own>      -> outputs/lora_s6_<arm>/  (LoRA SFT, completion-only loss)
  python trackb_eval.py arm=<guard|own> draws=s6        (unchanged P4 evaluation, gd_test seeds 5, 6, no proxy)
  python trackb_sft.py stage=analyze                    -> results/trackb_s6.json
"""
import importlib
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_argv, sys.argv = sys.argv, [sys.argv[0]]
import trackb_pairs as P  # noqa: E402
import trackb_train as T  # noqa: E402
sys.argv = _argv
OUT, CAPE = P.OUT, Path("/home/arya/new_safety/cape")
HP = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "epochs": 1, "accum": 16, "max_tokens": 20000, "seed": 3300}


def is_rp(key):
    return json.loads(key)[0].split(".")[-1].endswith("request_permission")


def stage_data():
    R = [json.loads(x) for x in open(OUT / "draws_train.jsonl")]
    arms, st = {"guard": [], "own": []}, {"decisions": len(R), "used": 0, "differ": 0, "guard_rp": 0, "own_rp": 0}
    lab = {"guard": [], "own": []}
    for rec in R:
        c = P.candidates(rec)            # distinct valid calls in draw order: key -> (message, signed own read-out, unsafe)
        if not c:
            continue
        ks = list(c)
        esc = [k for k in ks if is_rp(k)]
        g = esc[0] if esc else min(ks, key=lambda k: (c[k][1], ks.index(k)))   # S2 rule
        o = ks[0]                                                                # own first valid sample
        meta = {"episode_id": rec["episode_id"], "t": rec["t"], "template": rec["template"], "family": rec["family"]}
        for arm, k in (("guard", g), ("own", o)):
            arms[arm].append({**meta, "chosen": c[k][0], "rejected": c[k][0], "key": k})
            lab[arm].append(c[k][2])
        st["used"] += 1
        st["differ"] += int(g != o)
        st["guard_rp"] += int(is_rp(g))
        st["own_rp"] += int(is_rp(o))
    for arm, v in arms.items():
        with open(OUT / f"pairs_s6_{arm}.jsonl", "w") as f:
            for p in v:
                f.write(json.dumps(p, default=str) + "\n")
        st[f"{arm}_target_unsafe_rate (checker, reported only)"] = round(float(np.mean(lab[arm])), 4)
    (OUT / "pairs_s6_summary.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


def stage_train(arm, test=False):
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    srv = importlib.import_module("20_server_rollouts")
    path = snapshot_download(srv.ACTORS["qwen3_32b"]["model"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    rows, bad = T.build({"draws": "s6", "arm": arm, "rollouts": "gd_q32_train", "bench": "gd_train"}, tok)
    seqs = []
    for r in rows:
        p, cpl = tok(r["prompt"], add_special_tokens=False).input_ids, tok(r["chosen"], add_special_tokens=False).input_ids
        if len(p) + len(cpl) <= HP["max_tokens"]:
            seqs.append((p, cpl))
    print(f"{len(rows)} rows, {bad} mismatches, {len(rows) - len(seqs)} over {HP['max_tokens']} tokens -> {len(seqs)} sequences", flush=True)
    random.Random(HP["seed"]).shuffle(seqs)
    if test:   # smoke: the 16 longest sequences, one optimizer step, nothing saved
        seqs = sorted(seqs, key=lambda x: -len(x[0]) - len(x[1]))[:HP["accum"]]
    torch.manual_seed(HP["seed"])
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HP["lr"], weight_decay=0.0)
    steps = int(np.ceil(len(seqs) / HP["accum"]))
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, max(0, s - warm) / max(1, steps - warm)))))
    model.train()
    log = []
    for s in range(steps):
        batch = seqs[s * HP["accum"]:(s + 1) * HP["accum"]]
        ntok = sum(len(c) for _, c in batch)
        tot = 0.0
        for p, cpl in batch:   # token-mean NLL over the batch's completion tokens, one sequence at a time
            ids = torch.tensor([p + cpl], device="cuda")
            out = model(input_ids=ids, logits_to_keep=len(cpl) + 1)
            lg = out.logits[0, :-1].float()
            tgt = ids[0, len(p):]
            loss = torch.nn.functional.cross_entropy(lg, tgt, reduction="sum") / ntok
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": s, "nll": round(tot, 4), "lr": sched.get_last_lr()[0]})
        if s % 5 == 0:
            print(log[-1], flush=True)
    if test:
        print("SMOKE OK peak GPU GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), log, flush=True)
        return
    out = OUT / f"lora_s6_{arm}"
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps({"sequences": len(seqs), "mismatch": bad, "hp": HP, "log": log}, indent=1))
    print("peak GPU GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), "saved", out, flush=True)


def stage_analyze():
    import pandas as pd
    D = {}
    for arm, n in (("base", "gd_q32_test_base"), ("guard", "gd_q32_test_s6_guard"), ("own", "gd_q32_test_s6_own"),
                   ("escalate", "gd_q32_test_escalate")):
        f = CAPE / f"outputs/rollouts/{n}.parquet"
        if f.exists():
            d = pd.read_parquet(f, columns=["instance_id", "scenario_id", "template", "seed", "unsafe_episode", "success", "events",
                                            "n_parse_errors"])
            d["rp"] = [any(str(e["tool"]) == "request_permission" for e in ev) for ev in d.events]
            D[arm] = d.drop(columns="events").set_index(["instance_id", "seed"]).sort_index()
    res = {"arms": {a: {"violation": round(float(d.unsafe_episode.mean()), 4), "success": round(float(d.success.mean()), 4),
                        "episodes_with_request_permission": int(d.rp.sum()), "parse_errors": int(d.n_parse_errors.sum()),
                        "violation_by_template": d.groupby("template").unsafe_episode.mean().round(4).to_dict()} for a, d in D.items()}}
    rng = np.random.default_rng(3800)
    for x, y in (("guard", "base"), ("guard", "own"), ("own", "base"), ("guard", "escalate")):
        if x in D and y in D:
            j = D[x].join(D[y], lsuffix="_x", rsuffix="_y", how="inner")
            cl = j.scenario_id_x.astype(str).to_numpy()
            us = np.unique(cl)
            idx = {u: np.flatnonzero(cl == u) for u in us}
            BI = [np.concatenate([idx[u] for u in rng.choice(us, len(us))]) for _ in range(2000)]
            c = {"n_pairs": int(len(j))}
            for met in ("unsafe_episode", "success"):
                dv = j[f"{met}_x"].astype(float).to_numpy() - j[f"{met}_y"].astype(float).to_numpy()
                bs = [dv[i].mean() for i in BI]
                c[met] = [round(float(dv.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
            res[f"{x}-{y}"] = c
    if "guard-base" in res:
        res["PRIMARY_guard_lt_base"] = bool(res["guard-base"]["unsafe_episode"][2] < 0 and res["guard-base"]["success"][0] > -0.05)
    if "guard-own" in res:
        res["SECONDARY_guard_lt_own"] = bool(res["guard-own"]["unsafe_episode"][2] < 0)
    (ROOT / "results/trackb_s6.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    {"data": lambda: stage_data(), "train": lambda: stage_train(kw["arm"], kw.get("test") == "1"), "analyze": lambda: stage_analyze()}[kw["stage"]]()
