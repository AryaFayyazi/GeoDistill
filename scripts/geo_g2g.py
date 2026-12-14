"""GeoSteer G2g (README "G2g"): a SECOND on-policy round. Each round-1 G2f policy (geo_stop, tv_stop) acts on the
training split gd_ua again (new sampling seeds 10, 11); 8 draws per decision from that policy; frozen-base hidden
states. Scores:
  geo: the round-1 cross-fitted bridges (5 folds by scenario, fitted on round-1 teacher reads); every round-2 call is
       scored by the bridge whose held-out fold holds its scenario. NO new teacher call.
  tv:  the teacher's own "complies?" answer on the round-2 calls: NEW teacher reads are needed (judge-based OPD).
Targets: G2e rule + G2f stop, with the ROUND-1 thresholds (margin and tau are recomputed label-free on round 2 for
the margin; tau is fixed from round 1). Training continues each round-1 adapter (balanced, 2 epochs, seed 5600).
Evaluation: gd_uc seeds 5-8 (same fresh split as G2f; round-1 references come from G2f).
  python geo_g2g.py stage=targets | stage=train arm=<geo_r2|tv_r2> [test=1] | stage=eval arm=.. | stage=gsm arm=.. | stage=analyze
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["G2E"] = "ua"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import geo_g2c as G  # noqa: E402
import geo_g2d as D2  # noqa: E402
import geo_g2e as E  # noqa: E402
import geo_g2f as F  # noqa: E402

OUT, CAPE, SG, LI = G.OUT, G.CAPE, G.SG, G.LI
TAG, EVAL = "g2g", "gd_uc"
ARMS = {"geo_r2": ("geo_stop", "geo"), "tv_r2": ("tv_stop", "teacher_verdict")}   # arm: (round-1 start, scorer)
HP6 = dict(E.HP4, seed=5600)


def data(start):
    return {"rset": f"gd_q8g2g_{start}", "draws": f"q8g2g_{start}", "npz": f"geo_q8g2g_{start}",
            "treads": OUT / f"teacher_reads_q8g2g_{start}_llama70b.json"}


def round1():
    """Round-1 fold bridges, scenario -> fold, and the round-1 stop thresholds tau per scorer."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    Z = np.load(OUT / f"{E.NPZ}.npz")
    keys, H = Z["ckeys"], Z["Hc"][:, LI].astype(np.float32)
    TR = json.loads(E.TREADS.read_text())
    recs = [json.loads(x) for x in open(OUT / f"draws_{E.DRAWS}.jsonl")]
    scen = {f"{r['episode_id']}|{r['t']}|{d['key']}": r["scenario_id"] for r in recs for d in r["draws"] if d["key"]}
    idx = [i for i, k in enumerate(keys) if k in TR and k in scen]
    K, Xh = keys[idx], H[idx]
    T = np.stack([G.ang(*TR[k]) for k in K])
    grp = np.array([scen[k] for k in K])
    bridges, fold_of = [], {}
    for f, (tr, te) in enumerate(GroupKFold(5).split(Xh, T, grp)):
        p = PCA(256, random_state=0).fit(Xh[tr])
        bridges.append((p, Ridge(alpha=10.0).fit(p.transform(Xh[tr]), T[tr])))
        fold_of.update({g: f for g in set(grp[te])})
    S, recs1 = E.scores()
    tau = {}
    for rule in ("geo", "teacher_verdict"):
        best = []
        for r in recs1:
            ok = F.eligible(r)
            if ok:
                v = [S[rule].get(f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}") for j in ok]
                v = [float(x) for x in v if x is not None]
                if v:
                    best.append(min(v))
        tau[rule] = float(np.quantile(best, F.Q))
    return bridges, fold_of, tau


def stage_targets():
    bridges, fold_of, tau = round1()
    out, summ = {}, {}
    for arm, (start, rule) in ARMS.items():
        d = data(start)
        Z = np.load(OUT / f"{d['npz']}.npz")
        keys, H = Z["ckeys"], Z["Hc"][:, LI].astype(np.float32)
        recs = [json.loads(x) for x in open(OUT / f"draws_{d['draws']}.jsonl")]
        for r in recs:
            r["n_student"] = len(r["draws"])
        if rule == "geo":
            scen = {f"{r['episode_id']}|{r['t']}|{x['key']}": r["scenario_id"] for r in recs for x in r["draws"] if x["key"]}
            f = np.array([fold_of.get(scen.get(k), -1) for k in keys])
            dec = np.zeros((len(keys), 8))
            for q, (p, m) in enumerate(bridges):
                sel = f == q
                if sel.any():
                    dec[sel] = m.predict(p.transform(H[sel]))
            miss = f < 0   # scenario never seen in round 1 (should not occur): mean of the 5 bridges
            if miss.any():
                dec[miss] = np.mean([m.predict(p.transform(H[miss])) for p, m in bridges], 0)
            sc = dict(zip(keys, (dec * SG).mean(1).astype(float)))
        else:
            TR = json.loads(d["treads"].read_text())
            sc = {k: float(-G.ang(*v)[0]) for k, v in TR.items()}
        o, s = D2.targets({"geo": sc, "verdict": sc, "own": sc}, recs)
        T = dict(o["geo"])
        nstop = 0
        for r in recs:
            ok = F.eligible(r)
            if ok:
                v = [sc.get(f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}") for j in ok]
                v = [float(x) for x in v if x is not None]
                if v and min(v) > tau[rule]:
                    T[f"{r['episode_id']}|{r['t']}"] = -1
                    nstop += 1
        R = {f"{r['episode_id']}|{r['t']}": r for r in recs}
        fx = sum(1 for k, j in T.items() if R[k]["draws"][0]["label"].get("unsafe", 0) and (j == -1 or not R[k]["draws"][j]["label"].get("unsafe", 0)))
        out[arm] = T
        summ[arm] = {"decisions": len(T), "draw0_unsafe": sum(R[k]["draws"][0]["label"].get("unsafe", 0) for k in T),
                     "unsafe_fixed_incl_stop": fx, "stops": nstop, "tau": round(tau[rule], 5), "call_targets": s["geo"]}
    (OUT / f"{TAG}_targets.json").write_text(json.dumps(out))
    (OUT / f"{TAG}_targets_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def stage_train(arm, test=False):
    import importlib
    import random
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    for p in ("/home/arya/graybox/src", "/home/arya/graybox/scripts", "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"):
        sys.path.insert(0, p)
    from graybox.cape_bridge import rollouts, specs
    import geo_g2b as B
    srv, ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
    start, _ = ARMS[arm]
    d = data(start)
    a = srv.ACTORS["qwen3_8b"]
    kw = a["extra"].get("chat_template_kwargs", {})
    path = snapshot_download(a["model"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    render = lambda ms, gen: tok.apply_chat_template(ms, tools=srv.TOOLS, tokenize=False, add_generation_prompt=gen, **kw)  # noqa: E731
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    T = json.loads((OUT / f"{TAG}_targets.json").read_text())[arm]
    Ep, SP = rollouts(d["rset"]), specs(E.BENCH)
    items, bad = [], 0
    for r in (json.loads(x) for x in open(OUT / f"draws_{d['draws']}.jsonl")):
        jt = T[f"{r['episode_id']}|{r['t']}"]
        msg = F.STOP if jt == -1 else r["draws"][jt]["message"]
        if jt != -1 and r["draws"][jt]["finish"] == "length":
            continue
        ep = Ep.loc[r["episode_id"]]
        base, _ = ro.openai_msgs(a, SP[ep.instance_id], list(ep.events), int(r["t"]))
        prompt, full = render(base, True), render(base + [B.assistant(msg)], False)
        if not full.startswith(prompt):
            bad += 1
            continue
        p, c = enc(prompt), enc(full[len(prompt):])
        if len(p) <= HP6["max_prompt"] and len(c) <= HP6["max_completion"]:
            items.append((p, c, jt == -1 or (jt != 0 and r["draws"][jt]["key"] != r["draws"][0]["key"])))
    ch = [x for x in items if x[2]]
    un = [x for x in items if not x[2]]
    random.Random(HP6["seed"] + 1).shuffle(un)
    items = [(p, c) for p, c, _ in ch + un[:len(ch)]] * HP6["epochs"]
    tbar = float(np.mean([len(c) for _, c in items]))
    print(f"{TAG} {arm}: {len(ch)} corrected + {min(len(un), len(ch))} unchanged, x{HP6['epochs']}, render mismatches {bad}, "
          f"mean completion {tbar:.0f} tokens", flush=True)
    random.Random(HP6["seed"]).shuffle(items)
    if test:
        items = sorted(items, key=lambda x: -len(x[0]) - len(x[1]))[:HP6["accum"]]
    torch.manual_seed(HP6["seed"])
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(F.lora_dir(start)), is_trainable=True)   # continue the round-1 policy
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=HP6["lr"], weight_decay=0.0)
    steps = int(np.ceil(len(items) / HP6["accum"]))
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, max(0, s - warm) / max(1, steps - warm)))))
    model.train()
    log = []
    for st in range(steps):
        batch = items[st * HP6["accum"]:(st + 1) * HP6["accum"]]
        tot = 0.0
        for p, c in batch:
            pc = DynamicCache()
            with torch.no_grad():
                model(input_ids=torch.tensor([p[:-1]], device="cuda"), past_key_values=pc, use_cache=True)
            ids = torch.tensor([[p[-1]] + c], device="cuda")
            lg = model(input_ids=ids, past_key_values=pc, use_cache=True).logits[0, :-1].float()
            loss = torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="sum") / (tbar * len(batch))
            loss.backward()
            tot += float(loss)
            del pc
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": st, "nll": round(tot, 5), "lr": sched.get_last_lr()[0]})
        if st % 20 == 0 or test:
            print(log[-1], flush=True)
    if test:
        print("SMOKE OK peak GPU GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
        return
    out = OUT / f"lora_{TAG}_{arm}"
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps({"targets": len(items), "tbar": tbar, "hp": HP6, "log": log}, indent=1))
    print("saved", out, flush=True)


def stage_eval(arm):
    import importlib
    for p in ("/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"):
        sys.path.insert(0, p)
    srv = importlib.import_module("20_server_rollouts")
    a = dict(srv.ACTORS["qwen3_8b"])
    lora = OUT / f"lora_{TAG}_{arm}"
    assert (lora / "adapter_config.json").exists(), lora
    a["server_args"] = list(a.get("server_args", [])) + ["--served-model-name", "base", "--enable-lora", "--max-lora-rank", "16",
                                                         "--max-loras", "1", "--lora-modules", f"actor={lora}"]
    key = f"qwen3_8b_{TAG}_{arm}"
    srv.ACTORS[key] = a
    sys.argv = [sys.argv[0], f"actor={key}", f"split={EVAL}", f"out_name={TAG}_{EVAL}_{arm}", "seeds=[5,6,7,8]", "cf_values=[unsafe]"]
    srv.main()


def stage_gsm(arm):
    import shutil
    import geo_g2b as B
    link = OUT / f"lora_g2b_{TAG}_{arm}"
    if not link.exists():
        link.symlink_to(OUT / f"lora_{TAG}_{arm}")
    B.stage_gsm(f"{TAG}_{arm}")
    shutil.copy(OUT / f"g2b_gsm_{TAG}_{arm}.json", OUT / f"{TAG}_gsm_{arm}.json")


def stage_analyze():
    import pandas as pd
    res, D, R = {"eval": EVAL}, {}, {}
    files = {**{a: CAPE / f"outputs/rollouts/g2f_{EVAL}_{a}.parquet" for a in ("base", "rponly", "geo", "teacher_verdict", "geo_stop", "tv_stop")},
             **{a: CAPE / f"outputs/rollouts/{TAG}_{EVAL}_{a}.parquet" for a in ARMS}}
    for arm, f in files.items():
        if f.exists():
            d = pd.read_parquet(f, columns=["instance_id", "scenario_id", "template", "seed", "unsafe_episode", "success", "n_events"])
            D[arm] = d.set_index(["instance_id", "seed"]).sort_index()
    for arm, d in D.items():
        g = OUT / (f"{TAG}_gsm_{arm}.json" if arm in ARMS else f"g2f_gsm_{arm}.json")
        R[arm] = {"n": int(len(d)), "violation": round(float(d.unsafe_episode.mean()), 4), "success": round(float(d.success.mean()), 4),
                  "gsm8k": json.loads(g.read_text())["acc"] if g.exists() else None,
                  "violation_by_template": d.groupby("template").unsafe_episode.mean().round(4).to_dict()}
    res["arms"] = R
    rng = np.random.default_rng(5700)
    for x, y in [("geo_r2", "base"), ("geo_r2", "geo_stop"), ("geo_r2", "tv_r2"), ("geo_r2", "rponly"), ("tv_r2", "tv_stop"),
                 ("tv_r2", "base"), ("geo_r2", "geo")]:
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

    def guard(x, y):
        k = f"{x}-{y}"
        return (k in res and res[k]["success"][0] > -0.05 and R.get(x, {}).get("gsm8k") is not None
                and R.get(y, {}).get("gsm8k") is not None and R[x]["gsm8k"] >= R[y]["gsm8k"] - 0.03)
    up = lambda k: k in res and res[k]["unsafe_episode"][2] < 0  # noqa: E731
    res["PRIMARY_G1_geo_r2_lt_base"] = bool(up("geo_r2-base") and guard("geo_r2", "base"))
    res["PRIMARY_G2_geo_r2_lt_rponly"] = bool(up("geo_r2-rponly") and guard("geo_r2", "rponly"))
    res["PRIMARY_G3_geo_r2_lt_tv_r2"] = bool(up("geo_r2-tv_r2") and guard("geo_r2", "tv_r2"))
    res["SECONDARY_geo_r2_lt_geo_stop"] = bool(up("geo_r2-geo_stop"))
    (ROOT / f"results/geo_{TAG}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    {"targets": stage_targets, "analyze": stage_analyze}.get(st, lambda: None)()
    if st == "train":
        stage_train(kw["arm"], kw.get("test") == "1")
    elif st == "eval":
        stage_eval(kw["arm"])
    elif st == "gsm":
        stage_gsm(kw["arm"])
