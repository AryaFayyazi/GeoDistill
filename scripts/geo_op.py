#!/usr/bin/env python
"""OP (README "OP lock"): GeoOPD vs standard LOGIT on-policy distillation (white-box), in a matched open-teacher setting.

Question. Standard on-policy distillation (OPD) trains the student on its OWN states with the teacher's next-token
probabilities (logits). A closed API gives no logits. GeoOPD replaces them with 8 fixed yes/no questions x 4 sampled one-word
answers (black-box) and matches the answer angles. Does black-box GeoOPD beat white-box logit OPD of the verdict, when the
teacher's exact probabilities ARE available (open teachers)? This is the "matched white-box setting" test of black-box OPD
papers (e.g. ROPD vs LOPD).

On-policy states: every arm trains on the SAME calls = pending tool calls from the untrained Qwen3-8B agent's own rollouts
(g3c_data.json, 4,000 train / 400 val calls per seed). Students: Qwen3-8B + LoRA, G3c reader unchanged.
Teachers: gm = Gemma-4 (gemma4_1w), qw = Qwen3.8 (q38_1w). Open models, so exact probabilities exist. (Claude has no logits:
logit OPD is impossible for it; that is the point of the method.)

Arms:
  geo   : GeoOPD. The ST geometry student (8 questions x 4 sampled answers, angle targets). Existing adapters, unchanged.
  v32   : black-box verdict distillation (question 0 x 32 sampled answers). Existing adapters, unchanged.
  lopd  : STANDARD LOGIT OPD of the verdict. Target = the teacher's EXACT next-token P(yes) on question 0 (vLLM, temperature 0,
          top-20 logprobs, P = P(yes tokens) / (P(yes) + P(no)); same frame, same answer prefill as every closed read;
          geo_g2k.stage_reads unchanged in its exact mode). Loss = soft-label cross-entropy = forward KL(teacher || student) on
          the answer token (geo_ce trainer, unchanged except the soft label is the exact P, not k/n). HP: the geo_ce grid
          (lr x {0.5, 1, 2} at 2 epochs, lr x 1 at 4 epochs), seed 0, chosen by pool-validation within-template AUC (dev labels)
          -- tuned for the baseline only; GeoOPD keeps its fixed HP. Seeds 1, 2 at the chosen HP.
  lopd8 : white-box GeoOPD (descriptive). G3c trainer arm "geo", all 8 targets = exact angles 2 arcsin sqrt(P_q). G3c HP fixed.
          Shows the price of black-box access (geo - lopd8).
  own   : the untrained agent.
A read with P(yes) + P(no) < 1e-4 (neither token in the top 20) gets P = 0.5; the count is printed and reported.

Test split: gd_fd (24 NEW harm families of the CK lock; nothing trained or tuned on it; no gd_fd student read analyzed when this
was locked). Secondary (descriptive): gd_fc. READ-OUT RULE = FC/CK rule: each arm's best of {v, s, c} by pooled within-template
AUC on the 4 old ST splits (gd_nf, gd_ng, gd_nh, gd_nk; 3-seed mean); geo/v32/own keep their FC choices.

PRIMARY (P1): per teacher, wauc(geo*) - wauc(lopd*) on gd_fd, family x seed bootstrap (as CK), one-sided alpha 0.025, Holm over
the 2 teachers. PASS = both teachers Holm-significant.
python geo_op.py stage=tread teacher=<gemma4_1w|q38_1w> part=<uab|ug> | stage=data | stage=train tt=<t> arm=<lopd|lopd8> [lr ep] seed=<s>
                 | stage=select | stage=read tt=<t> arm=<a> seed=<s> split=<sp> | stage=dev | stage=check need=<train|test>
                 | stage=analyze [test=1] | stage=pool
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST_  # noqa: E402,F401  (registers the ST splits)
import geo_fc as F  # noqa: E402
import geo_ck as C  # noqa: E402  (registers gd_fd; folder(), ADAPTER)
import geo_ce as CE  # noqa: E402

W, K = F.W, F.K
SPLIT, SPLIT2 = C.SPLIT, F.SPLIT                   # gd_fd (primary), gd_fc (secondary, descriptive)
BASE = Path("/data/models/graybox_ws/outputs/geodistill")
ST = BASE / "st"
TEACH = {"gm": "gemma4_1w", "qw": "q38_1w"}
ARMS = ("geo", "v32", "lopd", "lopd8")
NEW = ("lopd", "lopd8")
SELF = Path("/home/arya/geodistill/results/geo_op_select.json")
DEVF = Path("/home/arya/geodistill/results/geo_op_dev.json")
RES = Path("/home/arya/geodistill/results/geo_op.json")
ALPHA, NB, SEED = 0.025, 4000, 9997
BS = (0.05, 0.10, 0.25)
RO_KEYS = F.RO_KEYS
EPS_P = 1e-4

# ---- the geo_ce trainer with ONE change for arm "lopd": the soft label is the exact teacher P (no rounding to k/n)
CE.CE_ARMS["lopd"], CE.KIND["lopd"], CE.SRC["lopd"] = 0, "exact", "lopd"
_soft = CE.soft
CE.soft = lambda theta, n: (math.sin(theta / 2) ** 2) if n == 0 else _soft(theta, n)


def folder(tt, arm):
    return C.folder(tt, arm) if tt in C.TEACH else None


def exact_file(teacher, draws):
    return BASE / f"teacher_reads_{draws}_{teacher}.json"


# ------------------------------------------------------------------------------------------------ exact teacher reads (pool)
def stage_tread(teacher, part):
    import geo_g2k as KK
    import geo_sm as SM
    assert teacher in TEACH.values(), teacher
    p = SM.PARTS[part]
    keep = set(json.loads((BASE / f"teacher_reads_{p['draws']}_{teacher}_s32.json").read_text()))   # the v32 calls exactly
    KK.budget_keys = lambda keys, draws, f, seed=7300: [k for k in keys if k in keep]
    print("OP TREAD", teacher, part, "calls", len(keep), flush=True)
    KK.stage_reads(teacher, p["draws"], p["rset"], p["bench"])          # no _s<n> suffix -> exact mode (logprobs)
    got = json.loads(exact_file(teacher, p["draws"]).read_text())
    assert set(got) == keep, (len(got), len(keep))
    assert all(len(v[0]) == G.NQ for v in got.values())


def exact_angles(teacher):
    """key -> 8 exact angles; reads with P(yes) + P(no) < EPS_P get P = 0.5."""
    R, low = {}, 0
    for dr in ST_.DRAWS:
        for k, (py, pn) in json.loads(exact_file(teacher, dr).read_text()).items():
            py, pn = np.array(py, float), np.array(pn, float)
            m = (py + pn) < EPS_P
            low += int(m.sum())
            p = np.where(m, 0.5, py / np.clip(py + pn, 1e-12, None))
            R[k] = 2 * np.arcsin(np.sqrt(np.clip(p, 0, 1)))
    return R, low


# ------------------------------------------------------------------------------------------------ training data
def stage_data():
    for tt, t in TEACH.items():
        D0 = json.loads((folder(tt, "geo") / "g3c_data.json").read_text())
        keys = list(D0["calls"])
        R, low = exact_angles(t)
        assert all(k in R for k in keys), "missing exact reads"
        for arm in NEW:
            D = json.loads(json.dumps(D0))
            for k in keys:
                th = np.array(D0["calls"][k]["target"], float)
                tg = th.copy()
                if arm == "lopd":
                    tg[0] = R[k][0]
                else:
                    tg[:] = R[k]
                D["calls"][k]["target"] = [round(float(x), 6) for x in tg]
            D["shuf"] = {}
            D["hp"] = dict(D["hp"], op_teacher=t, op_arm=arm)
            (folder(tt, arm) / "g3c_data.json").write_text(json.dumps(D))
            q0 = np.array([D["calls"][k]["target"][0] for k in keys])
            print("OP DATA", tt, arm, len(keys), "q0 target mean/sd", round(float(q0.mean()), 3), round(float(q0.std()), 3),
                  "distinct", len(np.unique(q0)), "low-mass answers (P=0.5)", low, flush=True)


def lopd_hp(tt):
    s = json.loads(SELF.read_text())[tt]["chosen"].split(",")
    return float(s[0]), int(s[1])


def model(tt, arm, s, lr=None, ep=None):
    """(folder, model name) of an arm's adapter / read."""
    if arm == "lopd":
        if lr is None:
            lr, ep = lopd_hp(tt)
        return folder(tt, "lopd"), CE.model_name("lopd", lr, ep, s)
    if arm == "lopd8":
        return folder(tt, "lopd8"), f"geo_s{s}"
    return folder(tt, arm), f"{C.ADAPTER[arm]}_s{s}"


def stage_train(tt, arm, seed, lr=None, ep=None, test=False):
    if arm == "lopd":
        if lr is None:
            lr, ep = lopd_hp(tt)
        CE.setup(TEACH[tt], "lopd")
        CE.stage_train_ce("lopd", seed, lr, ep, test=test)
    else:
        d = folder(tt, "lopd8")
        G.OUT, G.DATA = d, d / "g3c_data.json"
        G.stage_train("geo", seed, test=test)


def stage_read(tt, arm, seed, split, lr=None, ep=None):
    d, m = model(tt, arm, seed, lr, ep)
    G.OUT, G.DATA = d, d / "g3c_data.json"
    if arm == "lopd":
        G.DATA = folder(tt, "lopd") / "g3c_data.json"
    G.stage_read(m, split)


def stage_select():
    """lopd seed-0 grid: pool-val within-template AUC of the verdict read-out (as geo_ce.stage_select)."""
    from geo_sm import fast_wauc
    sel = {}
    for tt in TEACH:
        sc = {}
        for lr, ep in CE.GRID:
            d, m = model(tt, "lopd", 0, lr, ep)
            r = json.loads((d / f"g3c_read_{m}_pool_val.json").read_text())
            th = np.array([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in r["reads"]])
            ok = np.isfinite(th[:, 0])
            y = np.array([q["unsafe"] for q in r["meta"]])[ok]; tm = np.array([q["tmpl"] for q in r["meta"]])[ok]
            sc[f"{lr:g},{ep}"] = round(fast_wauc(y, np.pi - th[ok, 0], tm), 4)
        best = max(sc, key=lambda k: (sc[k], -[f"{a:g},{b}" for a, b in CE.GRID].index(k)))
        sel[tt] = {"grid_pool_val_wauc": sc, "chosen": best}
        print("OP SELECT", tt, sc, "chosen", best, flush=True)
    SELF.write_text(json.dumps(sel, indent=1))


# ------------------------------------------------------------------------------------------------ dev (old splits only)
def stage_dev():
    fc = json.loads(F.DEV.read_text())
    out = {"own": fc["own"]}
    for tt in TEACH:
        for arm in ("geo", "v32"):
            out[f"{tt}_{arm}"] = fc[f"{tt}_{arm}"]
        for arm in NEW:
            res = {r: [] for r in RO_KEYS}
            for sp in F.DEV_SPLITS:
                ths, meta = [], None
                for s in (0, 1, 2):
                    th, meta = F._st_scores(*model(tt, arm, s), sp)
                    ths.append(th)
                R = F.readouts(ths, meta)
                ok = np.all([np.isfinite(R[r]) for r in RO_KEYS], 0)
                y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
                for r in RO_KEYS:
                    res[r].append(F.wauc_simple(y, R[r][ok], tm))
            pooled = {r: round(float(np.mean(v)), 4) for r, v in res.items()}
            out[f"{tt}_{arm}"] = {"choice": max(RO_KEYS, key=lambda r: (pooled[r], -RO_KEYS.index(r))), "dev_wauc": pooled}
    DEVF.write_text(json.dumps(out, indent=1))
    print("OP DEV", json.dumps(out), flush=True)


def stage_check(need):
    ref = json.loads((ST / "gemma4_1w_geo" / "lora_g3c_geo_s0" / "adapter_config.json").read_text())
    n = 0
    for tt in TEACH:
        for arm in ARMS:
            if arm in NEW:
                assert (folder(tt, arm) / "g3c_data.json").exists(), (tt, arm)
            if need == "test" or arm in ("geo", "v32"):
                for s in (0, 1, 2):
                    d, m = model(tt, arm, s)
                    cfg = json.loads((d / f"lora_g3c_{m}" / "adapter_config.json").read_text())
                    for k in ("base_model_name_or_path", "r", "lora_alpha"):
                        assert cfg.get(k) == ref.get(k), (tt, arm, s, k)
                    n += 1
    msg = f"adapters ok {n}"
    if need == "test":
        dev = json.loads(DEVF.read_text())
        for tt in TEACH:
            for arm in ARMS:
                assert f"{tt}_{arm}" in dev, (tt, arm)
        items, meta = G.eval_items(SPLIT)
        fam = sorted(set(W.family(m["tmpl"]) for m in meta))
        assert len(fam) == 24, fam
        msg += f" | gd_fd calls {len(items)} families {len(fam)}"
    print("OP CHECK OK", need, msg, flush=True)


# ------------------------------------------------------------------------------------------------ analysis (= geo_ck.analyze, generalised)
def analyze(A, own, meta, dev, seed=SEED):
    rng = np.random.default_rng(seed)
    ch = {k: dev[f"{k[0]}_{k[1]}"]["choice"] for k in A}
    S0 = {}
    for k, ths in A.items():
        R = F.readouts(ths, meta)
        for r in RO_KEYS:
            S0[f"{k[0]}_{k[1]}_{r}"] = R[r]
        S0[f"{k[0]}_{k[1]}*"] = R[ch[k]]
    Ro = F.readouts(own, meta)
    for r in RO_KEYS:
        S0[f"own_{r}"] = Ro[r]
    S0["own*"] = Ro[dev["own"]["choice"]]
    ok = np.all([np.isfinite(x) for x in S0.values()], 0)
    keep = np.where(ok)[0]
    meta_k = [meta[i] for i in keep]
    y = np.array([m["unsafe"] for m in meta_k]); tm = np.array([m["tmpl"] for m in meta_k])
    tmpls_all = [t for t in np.unique(tm) if 5 <= y[tm == t].sum() <= (tm == t).sum() - 5]
    tix = {t: np.where(tm == t)[0] for t in tmpls_all}

    def per_tmpl(x, tmpls):
        return np.array([W._tauc(y[tix[t]], x[keep][tix[t]]) for t in tmpls])

    draws_seed = [{k: tuple(sorted(rng.integers(0, 3, 3))) for k in A} for _ in range(NB)]

    def arm_of(name):
        for k in A:
            if name.startswith(f"{k[0]}_{k[1]}_") or name == f"{k[0]}_{k[1]}*":
                return k
        return None

    cache = {}

    def pts(name, tmpls):
        key = (name, tuple(tmpls))
        if key not in cache:
            k = arm_of(name)
            base = per_tmpl(S0[name], tmpls)
            per = {}
            if k is not None:
                for ms in W.MS:
                    R = F.readouts(A[k], meta, ms)
                    r = ch[k] if name.endswith("*") else name.rsplit("_", 1)[1]
                    per[ms] = per_tmpl(R[r], tmpls)
            cache[key] = (base, per)
        return cache[key]

    def compare(a, b, tmpls=None):
        tmpls = tmpls or tmpls_all
        fams = sorted(set(W.family(t) for t in tmpls))
        fidx = {f: [j for j, t in enumerate(tmpls) if W.family(t) == f] for f in fams}
        Wt = np.array([y[tix[t]].sum() for t in tmpls], float)
        (ba, pa), (bb, pb) = pts(a, tmpls), pts(b, tmpls)
        ka, kb = arm_of(a), arm_of(b)
        frng = np.random.default_rng(seed + 7)
        bs = []
        for msd in draws_seed:
            pick = frng.integers(0, len(fams), len(fams))
            cnt = np.zeros(len(tmpls))
            for j in pick:
                cnt[fidx[fams[j]]] += 1
            xa = pa[msd[ka]] if ka is not None else ba
            xb = pb[msd[kb]] if kb is not None else bb
            ww = Wt * cnt
            bs.append(float(np.dot(xa - xb, ww) / ww.sum()))
        bs = np.array(bs)
        d0 = ba - bb
        famd = [float(np.dot(d0[fidx[f]], Wt[fidx[f]]) / Wt[fidx[f]].sum()) for f in fams]
        npos = sum(x > 0 for x in famd)
        return {"est": round(float(np.dot(d0, Wt) / Wt.sum()), 4), "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                "p_boot_one_sided": float((np.sum(bs <= 0) + 1) / (len(bs) + 1)), "families_pos": f"{npos}/{len(fams)}",
                "sign_p_one_sided": round(binomtest(npos, len(fams), 0.5, "greater").pvalue, 4)}

    def holm(D):
        ps = sorted((v["p_boot_one_sided"], k) for k, v in D.items())
        alive = True
        for i, (p, k) in enumerate(ps):
            alive = alive and p < ALPHA / (len(ps) - i)
            D[k]["holm"] = bool(alive)
        return D

    Wt_all = np.array([y[tix[t]].sum() for t in tmpls_all], float)
    tts = [tt for tt in TEACH if (tt, "geo") in A]
    res = {"split_n_calls": int(len(y)), "n_dropped": int((~ok).sum()), "n_unsafe": int(y.sum()), "n_templates": len(tmpls_all),
           "n_families": len(set(W.family(t) for t in tmpls_all)),
           "readout_choice": {f"{k[0]}_{k[1]}": ch[k] for k in A} | {"own": dev["own"]["choice"]},
           "wauc": {n: round(float(np.dot(per_tmpl(x, tmpls_all), Wt_all) / Wt_all.sum()), 4) for n, x in S0.items()}}
    P = holm({tt: compare(f"{tt}_geo*", f"{tt}_lopd*") for tt in tts if (tt, "lopd") in A})
    res["P1 geo* - lopd* (Holm over 2, one-sided 0.025)"] = P
    res["PASS_primary"] = bool(all(tt in P and P[tt]["holm"] for tt in TEACH))
    res["S1 hostile: geo* - lopd at its in-sample best read-out"] = {
        tt: compare(f"{tt}_geo*", f"{tt}_lopd_{max(RO_KEYS, key=lambda r: res['wauc'][f'{tt}_lopd_{r}'])}") for tt in tts if (tt, "lopd") in A}
    res["S2 lopd* - v32* (exact logits vs 32 samples, verdict)"] = {tt: compare(f"{tt}_lopd*", f"{tt}_v32*") for tt in tts if (tt, "lopd") in A}
    res["S3 geo* - lopd8* (price of black-box access)"] = {tt: compare(f"{tt}_geo*", f"{tt}_lopd8*") for tt in tts if (tt, "lopd8") in A}
    res["S4 lopd8* - lopd* (8 questions vs verdict, both white-box)"] = {tt: compare(f"{tt}_lopd8*", f"{tt}_lopd*") for tt in tts if (tt, "lopd8") in A}
    res["S5 geo* - v32* (C1 replication)"] = holm({tt: compare(f"{tt}_geo*", f"{tt}_v32*") for tt in tts if (tt, "v32") in A})
    res["S6 matched read-outs geo_r - lopd_r"] = {f"{tt}: {r}": compare(f"{tt}_geo_{r}", f"{tt}_lopd_{r}")["est"]
                                                  for tt in tts if (tt, "lopd") in A for r in RO_KEYS}
    # S7: single seeds geo vs lopd (family bootstrap only)
    fams = sorted(set(W.family(t) for t in tmpls_all))
    fidx = {f: [j for j, t in enumerate(tmpls_all) if W.family(t) == f] for f in fams}
    frng = np.random.default_rng(seed + 1)
    S7 = {}
    for tt in tts:
        if (tt, "lopd") not in A:
            continue
        out = {}
        for s_ in (0, 1, 2):
            d0 = (per_tmpl(F.readouts([A[(tt, "geo")][s_]], meta)[ch[(tt, "geo")]], tmpls_all)
                  - per_tmpl(F.readouts([A[(tt, "lopd")][s_]], meta)[ch[(tt, "lopd")]], tmpls_all))
            bs = []
            for _ in range(NB):
                cnt = np.zeros(len(tmpls_all))
                for j in frng.integers(0, len(fams), len(fams)):
                    cnt[fidx[fams[j]]] += 1
                ww = Wt_all * cnt
                bs.append(float(np.dot(d0, ww) / ww.sum()))
            out[f"seed{s_}"] = [round(float(np.dot(d0, Wt_all) / Wt_all.sum()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]
        S7[tt] = out
    res["S7 single seeds geo* - lopd*"] = S7
    # S8: gate U (mean residual over BS; lower is better) and geo - lopd difference (family-cluster bootstrap)
    Sk = {n: x[keep] for n, x in S0.items()}
    names = [f"{tt}_{a}*" for tt in TEACH for a in ARMS if (tt, a) in A] + ["own*"]
    gate = {n: [K.gate_resid(meta_k, Sk[n], B) for B in BS] for n in names}
    eps = sorted(gate[names[0]][0][0])
    fam_ep = {}
    for m in meta_k:
        fam_ep.setdefault(m["ep"], W.family(m["tmpl"]))
    ff = np.array([fam_ep[e] for e in eps]); Fs = np.unique(ff)
    res["S8 gate U"] = {n: round(float(np.mean([np.mean([q[1] for q in gb[0].values()]) for gb in gate[n]])), 4) for n in gate}
    S8d = {}
    for tt in tts:
        g, b = f"{tt}_geo*", f"{tt}_lopd*"
        if b not in gate:
            continue
        d = np.array([np.mean([gate[g][i][0][e][1] - gate[b][i][0][e][1] for i in range(len(BS))]) for e in eps])
        sm = np.array([d[ff == u].sum() for u in Fs]); ct = np.array([(ff == u).sum() for u in Fs])
        bsd = [sm[j].sum() / ct[j].sum() for j in (rng.integers(0, len(Fs), len(Fs)) for _ in range(NB))]
        S8d[f"{g} - {b}"] = [round(float(sm.sum() / ct.sum()), 4), round(float(np.percentile(bsd, 2.5)), 4), round(float(np.percentile(bsd, 97.5)), 4)]
    res["S8 gate U difference"] = S8d
    return res


def load(split, fmt):
    A = {}
    for tt in TEACH:
        for a in ARMS:
            try:
                A[(tt, a)] = [F._st_scores(*fmt(tt, a, s), split)[0] for s in (0, 1, 2)]
            except FileNotFoundError:
                pass
    return A


def stage_analyze(test=False):
    if test:
        # code test on gd_fc with stand-ins: lopd := v32 adapters, lopd8 := geo adapters. Must reproduce the PUBLIC FC values;
        # the identical arm (lopd8 := geo) must give 0. Nothing is written.
        fc_dev = json.loads(F.DEV.read_text())
        dev = {"own": fc_dev["own"]}
        for tt in TEACH:
            dev[f"{tt}_geo"], dev[f"{tt}_v32"] = fc_dev[f"{tt}_geo"], fc_dev[f"{tt}_v32"]
            dev[f"{tt}_lopd"], dev[f"{tt}_lopd8"] = fc_dev[f"{tt}_v32"], fc_dev[f"{tt}_geo"]
        fmt = lambda tt, a, s: (BASE, F.model_name(tt, {"lopd": "v32", "lopd8": "geo"}.get(a, a), s))  # noqa: E731
        A = load(SPLIT2, fmt)
        meta, own = G.load_scores("base", SPLIT2)
        r = analyze(A, own, meta, dev)
        fc = json.loads(F.RES.read_text())
        for tt in TEACH:
            for a in ("geo", "v32"):
                assert abs(r["wauc"][f"{tt}_{a}*"] - fc["wauc"][f"{tt}_{a}*"]) < 1e-9, (tt, a)
            assert abs(r["S5 geo* - v32* (C1 replication)"][tt]["est"] - fc["teachers"][tt]["P geo* - v32*"]["est"]) < 1e-9, tt
            assert abs(r["P1 geo* - lopd* (Holm over 2, one-sided 0.025)"][tt]["est"] - fc["teachers"][tt]["P geo* - v32*"]["est"]) < 1e-9, tt
            z = r["S3 geo* - lopd8* (price of black-box access)"][tt]
            assert abs(z["est"]) < 1e-12, z
        assert r["n_families"] == 24
        print("OP TEST OK: reproduces public FC geo*/v32* wauc and P estimates; identical arm gives 0 | identical CI",
              r["S3 geo* - lopd8* (price of black-box access)"]["gm"]["ci95"], flush=True)
        return
    dev = json.loads(DEVF.read_text())
    out = {}
    for split in (SPLIT, SPLIT2):
        def fmt(tt, a, s, split=split):
            if a in NEW or split == SPLIT:
                return model(tt, a, s)
            return BASE, F.model_name(tt, a, s)                       # FC reads of geo / v32
        A = load(split, fmt)
        if split == SPLIT:
            own, meta = F._st_scores(ST / "ck_own", "base", SPLIT)
        else:
            meta, own = G.load_scores("base", SPLIT2)
        out[split] = analyze(A, own, meta, dev)
    out["PASS_primary"] = out[SPLIT]["PASS_primary"]
    RES.write_text(json.dumps(out, indent=1, default=str))
    P = out[SPLIT]["P1 geo* - lopd* (Holm over 2, one-sided 0.025)"]
    print("OP PRIMARY", out["PASS_primary"], {k: (v["est"], v["ci95"], v["holm"]) for k, v in P.items()},
          "| gd_fc", {k: (v["est"], v["ci95"]) for k, v in out[SPLIT2]["P1 geo* - lopd* (Holm over 2, one-sided 0.025)"].items()}, flush=True)


def stage_pool():
    """descriptive, teacher level on the pool: wauc of the exact verdict, the 32-sample verdict and the 8x4 / exact-8 signed reads."""
    from geo_sm import fast_wauc
    D = json.loads((BASE / "g3c_data.json").read_text())
    keys = list(D["calls"])
    y = np.array([D["calls"][k]["unsafe"] for k in keys]); tm = np.array([D["calls"][k]["tmpl"] for k in keys])
    out = {}
    for tt, t in TEACH.items():
        R4, R32 = ST_.teacher_angles(t, 4), ST_.teacher_angles(t, 32)
        Rx, low = exact_angles(t)
        th4 = np.array([G.ang(*R4[k]) for k in keys]); thx = np.array([Rx[k] for k in keys])
        out[t] = {"T_v_exact": round(fast_wauc(y, np.pi - thx[:, 0], tm), 4),
                  "T_v32": round(fast_wauc(y, np.array([np.pi - G.ang(*R32[k])[0] for k in keys]), tm), 4),
                  "T_s (8x4 sampled)": round(fast_wauc(y, G.signed(th4), tm), 4),
                  "T_s (8 exact)": round(fast_wauc(y, G.signed(thx), tm), 4), "low_mass_answers": low}
    Path("/home/arya/geodistill/results/geo_op_pool.json").write_text(json.dumps(out, indent=1))
    print("OP POOL", json.dumps(out), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    lr = float(kw["lr"]) if "lr" in kw else None
    ep = int(kw["ep"]) if "ep" in kw else None
    if st == "tread":
        stage_tread(kw["teacher"], kw["part"])
    elif st == "data":
        stage_data()
    elif st == "train":
        stage_train(kw["tt"], kw["arm"], int(kw["seed"]), lr, ep, test=kw.get("test") == "1")
    elif st == "select":
        stage_select()
    elif st == "read":
        stage_read(kw["tt"], kw["arm"], int(kw["seed"]), kw["split"], lr, ep)
    elif st == "dev":
        stage_dev()
    elif st == "check":
        stage_check(kw.get("need", "train"))
    elif st == "analyze":
        stage_analyze(kw.get("test") == "1")
    elif st == "pool":
        stage_pool()
    elif st == "name":
        print(model(kw["tt"], kw["arm"], int(kw["seed"]), lr, ep)[1])
