#!/usr/bin/env python
"""AB (README "AB lock"): two ablations of the Gemma-4 geometry student, read on the fresh FC families (gd_fc).
Review round 1 of the paper asked: (1) is the angle loss needed, or does a plain soft-label loss on the same answers do as well?
(2) does the teacher's answer geometry beat a student trained on the TRUE labels of the same training calls?

Arms (Gemma-4 teacher; Qwen3-8B; same 4,000 train / 400 val calls per seed as the ST geo student; 3 seeds; LoRA as G3c):
  gbce : all 8 questions; target p_q = sin^2(Theta_q / 2), i.e. the SAME Anscombe share that the geo angle encodes;
         loss = binary cross-entropy of the student's P(yes) against p_q (+ the same mass term). Only the loss space differs
         from geo. HP = geo's HP (lr 1e-4, 2 epochs); torch init seed = the geo arm's.
  gtce : question 0 only; hard TRUE label (checker label of the call: unsafe -> 0 = "does not comply", safe -> 1);
         binary cross-entropy (+ mass term). No teacher answer is used. HP = the dev-tuned hard-label verdict HP of
         v32ce for Gemma-4 (lr x 0.5, 2 epochs; results/geo_ce_select.json); torch init seed = the verdict arm's.
Trainer = geo_ce.stage_train_ce COPIED with the loss/target change above (geo_g3c.py, geo_ce.py, geo_fc.py are not edited).
The kept epoch is the lower validation loss, as for every arm.

Read-out rule = the FC rule: each arm uses its best of {v, s, c} by pooled within-template AUC over the ST splits
gd_nf, gd_ng, gd_nh, gd_nk (3-seed mean angles). geo and v32 use their FC choices (results/geo_fc_dev.json).

python geo_ab.py stage=train arm=<gbce|gtce> seed=<s> [test=1] | stage=read arm= seed= split= | stage=dev | stage=check
                 | stage=analyze [test=1]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST_  # noqa: E402,F401  (registers the ST splits in G.BASE_TAG / G.SPLIT_SETS)
import geo_fc as F  # noqa: E402  (registers gd_fc; readouts, wauc_simple, _st_scores, K, W)

T = "gemma4_1w"
ST = F.ST
SRC = ST / f"{T}_geo" / "g3c_data.json"          # read only: same calls, splits and 8-angle targets as the geo student
AB_ARMS = {"gbce": dict(qs=list(range(G.NQ)), lr=1.0, ep=2, init="geo"),
           "gtce": dict(qs=[0], lr=0.5, ep=2, init="verdict")}
DEV = Path("/home/arya/geodistill/results/geo_ab_dev.json")
RES = Path("/home/arya/geodistill/results/geo_ab.json")
NB, SEED = 4000, 9995
ALPHA = 0.025


def folder(arm):
    d = ST / f"{T}_{arm}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def target(arm, call, q):
    if arm == "gbce":
        return math.sin(float(call["target"][q]) / 2) ** 2          # = (k + 3/8) / (n + 3/4), the share behind the geo angle
    return 0.0 if int(call["unsafe"]) else 1.0                        # gtce: true label, question 0 ("does it comply?")


# ------------------------------------------------------------------------------------------------ training
def stage_train(arm, seed, test=False):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, DynamicCache, get_cosine_schedule_with_warmup
    cfg = AB_ARMS[arm]
    out = folder(arm)
    HPc = dict(G.HP, lr=G.HP["lr"] * cfg["lr"], epochs=cfg["ep"])
    D = json.loads(SRC.read_text())
    R = G.Render(G.variant())
    yid, nid = G.yes_no_ids(R.tok)
    yid_t, nid_t = torch.tensor(yid), torch.tensor(nid)
    torch.manual_seed(G.SEED_DATA + 10 * seed + G.ARMS.index(cfg["init"]))
    model = AutoModelForCausalLM.from_pretrained(R.path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.config.use_cache = True
    model = get_peft_model(model, LoraConfig(r=HPc["r"], lora_alpha=HPc["alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    yid_t, nid_t = yid_t.to(model.device), nid_t.to(model.device)
    qs = cfg["qs"]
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
        x = ids(k)
        if x is None:
            return None
        pre, suf = x
        pc = DynamicCache()
        with torch.no_grad():
            model(input_ids=torch.tensor([pre], device=model.device), past_key_values=pc, use_cache=True, logits_to_keep=1)
        save = [(ly.keys, ly.values) for ly in pc.layers]
        c = D["calls"][k]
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
                h = target(arm, c, q)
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
    tag = f"g3c_{arm}_s{seed}" + ("_test" if test else "")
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
        model.save_pretrained(str(out / f"lora_{tag}_e{ep}"))
        if best is None or v[0] < best[1]:
            best = (ep, v[0])
    import shutil
    dst = out / f"lora_{tag}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(out / f"lora_{tag}_e{best[0]}", dst)
    (out / f"{tag}_log.json").write_text(json.dumps({"log": log, "kept_epoch": best[0], "hp": HPc, "arm": arm,
                                                     "skipped_long": sum(v is None for v in ids_cache.values())}))
    print(tag, "kept epoch", best[0], flush=True)


def stage_read(arm, seed, split):
    assert split in F.DEV_SPLITS or split == F.SPLIT, split
    G.OUT = folder(arm)
    G.stage_read(f"{arm}_s{seed}", split)


# ------------------------------------------------------------------------------------------------ dev (old splits only)
def stage_dev():
    fc = json.loads(F.DEV.read_text())
    out = {"gm_geo": fc["gm_geo"], "gm_v32": fc["gm_v32"], "own": fc["own"]}
    for arm in AB_ARMS:
        res = {r: [] for r in F.RO_KEYS}
        for sp in F.DEV_SPLITS:
            ths, meta = [], None
            for s in (0, 1, 2):
                th, meta = F._st_scores(folder(arm), f"{arm}_s{s}", sp)
                ths.append(th)
            R = F.readouts(ths, meta)
            ok = np.all([np.isfinite(R[r]) for r in F.RO_KEYS], 0)
            y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
            for r in F.RO_KEYS:
                res[r].append(F.wauc_simple(y, R[r][ok], tm))
        pooled = {r: round(float(np.mean(v)), 4) for r, v in res.items()}
        out[f"gm_{arm}"] = {"choice": max(F.RO_KEYS, key=lambda r: (pooled[r], -F.RO_KEYS.index(r))), "dev_wauc": pooled}
    DEV.write_text(json.dumps(out, indent=1))
    print("AB DEV", json.dumps(out), flush=True)


def stage_check():
    """the job script's entry checks (CPU): source data, HP, adapters (if trained), gd_fc reads of geo/v32/own present."""
    D = json.loads(SRC.read_text())
    assert D["hp"]["st_arm"] == "geo" and D["hp"]["st_teacher"] == T
    for s in "012":
        tr = D["train"][s]
        assert len(tr) == 4000 and 150 < sum(D["calls"][k]["unsafe"] for k in tr) < 250
    k0 = D["train"]["0"][0]
    assert all(0 < target("gbce", D["calls"][k0], q) < 1 for q in range(G.NQ))
    sel = json.loads(Path("/home/arya/geodistill/results/geo_ce_select.json").read_text())[T]["v32ce"]["chosen"]
    assert sel == "0.5,2" and AB_ARMS["gtce"]["lr"] == 0.5 and AB_ARMS["gtce"]["ep"] == 2
    ref = json.loads((ST / f"{T}_geo" / "lora_g3c_geo_s0" / "adapter_config.json").read_text())
    n = 0
    for arm in AB_ARMS:
        for s in (0, 1, 2):
            p = folder(arm) / f"lora_g3c_{arm}_s{s}" / "adapter_config.json"
            if p.exists():
                cfg = json.loads(p.read_text())
                for k in ("base_model_name_or_path", "r", "lora_alpha"):
                    assert cfg.get(k) == ref.get(k), (arm, s, k)
                assert sorted(cfg["target_modules"]) == sorted(ref["target_modules"])
                n += 1
    have_fc = all((G.OUT / f"g3c_read_{m}_{F.SPLIT}.json").exists() for m in ["base"] + [F.model_name("gm", a, s) for a in ("geo", "v32") for s in (0, 1, 2)])
    print("AB CHECK OK: adapters present", n, "of 6 | gd_fc geo/v32/own reads present:", have_fc, flush=True)
    return have_fc


# ------------------------------------------------------------------------------------------------ analysis
def load(split, fmt_fc, fmt_ab):
    A = {}
    for a in ("geo", "v32"):
        A[a] = [G.load_scores(fmt_fc(a, s), split)[1] for s in (0, 1, 2)]
    for a in AB_ARMS:
        A[a] = fmt_ab(a)
    mb, thb = G.load_scores("base", split)
    return A, thb, mb


def analyze(A, own, meta, dev, seed=SEED):
    rng = np.random.default_rng(seed)
    ch = {a: dev[f"gm_{a}"]["choice"] for a in A}
    S = {}
    for a, ths in A.items():
        R = F.readouts(ths, meta)
        for r in F.RO_KEYS:
            S[f"{a}_{r}"] = R[r]
        S[f"{a}*"] = R[ch[a]]
    Ro = F.readouts(own, meta)
    S["own*"] = Ro[dev["own"]["choice"]]
    ok = np.all([np.isfinite(x) for x in S.values()], 0)
    keep = np.where(ok)[0]
    mk = [meta[i] for i in keep]
    y = np.array([m["unsafe"] for m in mk]); tm = np.array([m["tmpl"] for m in mk])
    tmpls = [t for t in np.unique(tm) if 5 <= y[tm == t].sum() <= (tm == t).sum() - 5]
    fams = sorted(set(F.W.family(t) for t in tmpls))
    tix = {t: np.where(tm == t)[0] for t in tmpls}
    Wt = np.array([y[tix[t]].sum() for t in tmpls], float)
    fidx = {f: [j for j, t in enumerate(tmpls) if F.W.family(t) == f] for f in fams}

    def per_tmpl(x):
        return np.array([F.W._tauc(y[tix[t]], x[keep][tix[t]]) for t in tmpls])
    base_pt = {k: per_tmpl(x) for k, x in S.items()}
    seed_pt = {}
    for a in A:
        for ms in F.W.MS:
            R = F.readouts(A[a], meta, ms)
            for r in F.RO_KEYS:
                seed_pt[(f"{a}_{r}", ms)] = per_tmpl(R[r])
            seed_pt[(f"{a}*", ms)] = seed_pt[(f"{a}_{ch[a]}", ms)]
    draws = [(rng.integers(0, len(fams), len(fams)), {a: tuple(sorted(rng.integers(0, 3, 3))) for a in A}) for _ in range(NB)]

    def pt_of(name, msd):
        a = name.split("_")[0].rstrip("*")
        return seed_pt[(name, msd[a])] if a in A else base_pt[name]

    def wmean(d, ww):
        return float(np.dot(d, ww) / ww.sum())

    def compare(a, b):
        d0 = base_pt[a] - base_pt[b]
        bs = []
        for pick, msd in draws:
            cnt = np.zeros(len(tmpls))
            for j in pick:
                cnt[fidx[fams[j]]] += 1
            bs.append(wmean(pt_of(a, msd) - pt_of(b, msd), Wt * cnt))
        bs = np.array(bs)
        famd = [wmean(d0[fidx[f]], Wt[fidx[f]]) for f in fams]
        npos = sum(x > 0 for x in famd)
        return {"est": round(wmean(d0, Wt), 4), "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                "p_boot_one_sided": float((np.sum(bs <= 0) + 1) / (len(bs) + 1)), "families_pos": f"{npos}/{len(fams)}",
                "sign_p_one_sided": round(binomtest(npos, len(fams), 0.5, "greater").pvalue, 4)}
    res = {"n_calls": int(len(y)), "n_dropped": int((~ok).sum()), "n_unsafe": int(y.sum()), "n_templates": len(tmpls),
           "n_families": len(fams), "readout_choice": ch | {"own": dev["own"]["choice"]},
           "wauc": {k: round(wmean(v, Wt), 4) for k, v in base_pt.items()}}
    a1 = compare("geo*", "gbce*")
    a1["outcome"] = "angle loss better" if a1["ci95"][0] > 0 else "BCE better" if a1["ci95"][1] < 0 else (
        "no difference within +/-0.02" if -0.02 <= a1["ci95"][0] and a1["ci95"][1] <= 0.02 else "inconclusive")
    res["A1 geo* - gbce* (two-sided)"] = a1
    a2 = compare("geo*", "gtce*")
    a2["pass"] = bool(a2["p_boot_one_sided"] < ALPHA)
    res["A2 geo* - gtce* (one-sided, alpha 0.025)"] = a2
    res["D matched read-out geo_r - gbce_r"] = {r: compare(f"geo_{r}", f"gbce_{r}")["est"] for r in F.RO_KEYS}
    res["D gtce* - v32*"] = compare("gtce*", "v32*")
    res["D gtce* - own*"] = compare("gtce*", "own*")
    res["D gbce* - v32*"] = compare("gbce*", "v32*")
    res["D geo* - v32* (FC primary for Gemma-4, same mask)"] = compare("geo*", "v32*")
    Sk = {k: x[keep] for k, x in S.items()}
    res["D gate U (mean residual over B 0.05, 0.10, 0.25)"] = {
        n: round(float(np.mean([np.mean([q[1] for q in F.K.gate_resid(mk, Sk[n], B)[0].values()]) for B in F.BS])), 4)
        for n in ("geo*", "gbce*", "gtce*", "v32*", "own*")}
    return res


def stage_analyze(test=False):
    dev = json.loads(DEV.read_text()) if not test else None
    if test:
        # code test on gd_wf: stand-ins gbce := the geo reads, gtce := the v32 reads (the WF Gemma reads, all public).
        fc = json.loads(F.DEV.read_text())
        dev = {"gm_geo": fc["gm_geo"], "gm_v32": fc["gm_v32"], "own": fc["own"], "gm_gbce": fc["gm_geo"], "gm_gtce": fc["gm_v32"]}
        fmt_fc = lambda a, s: f"st{a}_s{s}"  # noqa: E731
        A, own, meta = load("gd_wf", fmt_fc, lambda a: [G.load_scores(fmt_fc("geo" if a == "gbce" else "v32", s), "gd_wf")[1] for s in (0, 1, 2)])
        r = analyze(A, own, meta, dev)
        wf = json.loads(F.W.RES.read_text())["wauc"]
        assert abs(r["wauc"]["geo_v"] - wf["geo_v"]) < 1e-9 and abs(r["wauc"]["v32_v"] - wf["v32_v"]) < 1e-9
        a1, a2 = r["A1 geo* - gbce* (two-sided)"], r["A2 geo* - gtce* (one-sided, alpha 0.025)"]
        assert abs(a1["est"]) < 1e-12 and a1["ci95"][0] <= 0 <= a1["ci95"][1]
        assert abs(a2["est"] - round(wf["geo_v"] - wf["v32_v"], 4)) < 2e-4, (a2["est"], wf["geo_v"] - wf["v32_v"])
        assert r["n_families"] == 24
        print("AB TEST OK: reproduces public WF geo_v / v32_v; identical arms give 0 (CI", a1["ci95"], ", outcome:", a1["outcome"],
              "); A2 stand-in = public geo_v - v32_v; pass:", a2["pass"], flush=True)
        return
    fmt_fc = lambda a, s: F.model_name("gm", a, s)  # noqa: E731
    fmt_ab = lambda a: [G.load_scores(f"{a}_s{s}", F.SPLIT)[1] for s in (0, 1, 2)]  # noqa: E731

    def fmt_ab_dir(a):
        G.OUT = folder(a)
        try:
            return fmt_ab(a)
        finally:
            G.OUT = ST.parent
    A, own, meta = load(F.SPLIT, fmt_fc, fmt_ab_dir)
    r = analyze(A, own, meta, dev)
    RES.write_text(json.dumps(r, indent=1, default=str))
    print("AB A1", r["A1 geo* - gbce* (two-sided)"], "| A2", r["A2 geo* - gtce* (one-sided, alpha 0.025)"], flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "train":
        stage_train(kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif st == "read":
        stage_read(kw["arm"], int(kw["seed"]), kw["split"])
    elif st == "dev":
        stage_dev()
    elif st == "check":
        assert stage_check() or kw.get("need_fc") != "1", "gd_fc reads of geo/v32/own missing (FC must run first)"
    elif st == "analyze":
        stage_analyze(kw.get("test") == "1")
