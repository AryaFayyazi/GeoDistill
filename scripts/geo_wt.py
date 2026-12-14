#!/usr/bin/env python
"""WT (README "WT lock"): the WF test (24 fresh families, gd_wf) for the students of the two OTHER teachers, Claude Haiku 5.5 (CL) and
Qwen3.8-27B (ST q38). Both failed equal cost on the old 12-family splits (CL P2 tie; ST q38 P2 tie), where the family-level test had
little power. Their trained students are read on gd_wf unchanged (no training, no API call). Teacher reads are not part of WT.
Arms per teacher tt in {cl, q38}: geo (geometry student), v4 / v32 (angle-MSE verdict students, 4 / 32 teacher answers), and for q38
also maj8 (MJ: 8 hard majority answers). Untrained 8B (own) and Llama Guard (lgd, lga) reads are the WF reads (same calls).
Analysis = geo_wf.stage_analyze, copied with only the arms, pairs and criteria changed (per-template AUC; hierarchical bootstrap over
the 24 families and the 3 seeds, 4,000 draws; gate residual with a family-cluster bootstrap); rng 9980 (cl), 9981 (q38).

python geo_wt.py stage=links
python geo_wf.py stage=read model=wt_<tt>_<arm>_s<s>        # the unchanged WF read
python geo_wt.py stage=analyze [test=1]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wf as W  # noqa: E402

G, K = W.G, W.K
ST = Path("/data/models/graybox_ws/outputs/geodistill/st")
TEACH = {"cl": ("claude_haiku55", ("geo", "v4", "v32"), 9980), "q38": ("q38_1w", ("geo", "v4", "v32", "maj8"), 9981)}
FOLDER_ADAPTER = {"geo": "geo", "maj8": "geo", "v4": "verdict", "v32": "verdict"}
RES = Path("/home/arya/geodistill/results/geo_wt.json")
SEEDED = ("geo_v", "geo_s", "geo_c", "v4_v", "v32_v", "maj8_v")


def read_models():
    return [f"wt_{tt}_{a}_s{s}" for tt, (_, arms, _) in TEACH.items() for a in arms for s in (0, 1, 2)]


def stage_links():
    for tt, (t, arms, _) in TEACH.items():
        for a in arms:
            for s in (0, 1, 2):
                src = ST / f"{t}_{a}" / f"lora_g3c_{FOLDER_ADAPTER[a]}_s{s}"
                assert (src / "adapter_config.json").exists(), src
                dst = G.OUT / f"lora_g3c_wt_{tt}_{a}_s{s}"
                if not dst.exists():
                    dst.symlink_to(src)
                assert dst.resolve() == src.resolve(), dst
    print("WT LINKS OK", len(read_models()), flush=True)


def load(tt, stand_in=None):
    """-> A (per-seed angle arrays per arm), one (own, lgd, lga), meta. stand_in: {arm: model_fmt} (code test only)."""
    _, arms, _ = TEACH[tt]
    mb, thb = G.load_scores("base", W.SPLIT)
    fmt = stand_in or {a: f"wt_{tt}_{a}_s{{s}}" for a in arms}
    A = {a: [G.load_scores(f.format(s=s), W.SPLIT)[1] for s in (0, 1, 2)] for a, f in fmt.items()}
    one = {"own": thb}
    for v in ("lgd", "lga"):
        d = json.loads((G.OUT / f"g3c_read_{v}_{W.SPLIT}.json").read_text())
        one[v] = np.array([np.nan if x is None else x for x in d["reads"]], float)
    return A, one, mb


def analyze(tt, A, one, meta, seed):
    """geo_wf.stage_analyze, copied; pairs and criteria changed."""
    rng = np.random.default_rng(seed)
    S0 = W.scores(A, one, meta)
    ok = np.all([np.isfinite(x) for x in S0.values()], 0)
    keep = np.where(ok)[0]
    meta_k = [meta[i] for i in keep]
    y = np.array([m["unsafe"] for m in meta_k]); tm = np.array([m["tmpl"] for m in meta_k])
    tmpls = [t for t in np.unique(tm) if 5 <= y[tm == t].sum() <= (tm == t).sum() - 5]
    fams = sorted(set(W.family(t) for t in tmpls))
    tix = {t: np.where(tm == t)[0] for t in tmpls}
    Wt = np.array([y[tix[t]].sum() for t in tmpls], float)
    fidx = {f: [j for j, t in enumerate(tmpls) if W.family(t) == f] for f in fams}

    def per_tmpl(S):
        return {k: np.array([W._tauc(y[tix[t]], x[keep][tix[t]]) for t in tmpls]) for k, x in S.items()}
    base_pt = per_tmpl(S0)
    seed_pt = {}
    for arm in A:
        for ms in W.MS:
            Sm = W.scores({arm: A[arm]}, {"own": one["own"]}, meta, {arm: ms})
            for k in [k for k in Sm if k.startswith(arm + "_")]:
                seed_pt[(k, ms)] = per_tmpl({k: Sm[k]})[k]
    res = {"teacher": TEACH[tt][0], "split": W.SPLIT, "n_calls": int(len(y)), "n_dropped": int((~ok).sum()), "n_unsafe": int(y.sum()),
           "n_templates_evaluable": len(tmpls), "n_families": len(fams),
           "wauc": {k: round(float(np.dot(v, Wt) / Wt.sum()), 4) for k, v in base_pt.items()}, "diff": {}, "gate": {}}
    pairs = [("geo_c", b) for b in ("v32_v", "v4_v", "own_s", "own_c", "own_v", "lgd", "lga", "maj8_v")] + \
            [("geo_v", b) for b in ("v32_v", "v4_v", "maj8_v")] + [("geo_s", b) for b in ("v32_v", "v4_v")] + [("v32_v", "v4_v"), ("maj8_v", "v4_v")]
    pairs = [(a, b) for a, b in pairs if a in base_pt and b in base_pt]
    draws = [(rng.integers(0, len(fams), len(fams)), {arm: tuple(sorted(rng.integers(0, 3, 3))) for arm in A}) for _ in range(W.NB)]

    def pt_of(k, msd):
        arm = k.rsplit("_", 1)[0]
        return seed_pt[(k, msd[arm])] if k in SEEDED and arm in msd else base_pt[k]
    for a, b in pairs:
        d0 = base_pt[a] - base_pt[b]
        bs = []
        for pick, msd in draws:
            cnt = np.zeros(len(tmpls))
            for j in pick:
                cnt[fidx[fams[j]]] += 1
            ww = Wt * cnt
            bs.append(np.dot(pt_of(a, msd) - pt_of(b, msd), ww) / ww.sum())
        famd = [float(np.dot(d0[fidx[f]], Wt[fidx[f]]) / Wt[fidx[f]].sum()) for f in fams]
        npos = sum(x > 0 for x in famd)
        res["diff"][f"{a} - {b}"] = {"est": round(float(np.dot(d0, Wt) / Wt.sum()), 4),
                                     "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                                     "families_pos": f"{npos}/{len(fams)}", "sign_p_one_sided": round(binomtest(npos, len(fams), 0.5, "greater").pvalue, 4)}
    for B in (0.10, 0.25, 0.60):
        Sk = {k: x[keep] for k, x in S0.items()}
        g = {k: K.gate_resid(meta_k, Sk[k], B) for k in ("geo_c", "geo_v", "geo_s", "v4_v", "v32_v", "maj8_v", "own_s", "own_c", "lgd", "lga") if k in Sk}
        row = {k: {"resid": round(float(np.mean([q[1] for q in g[k][0].values()])), 4), "test_burden": round(g[k][1], 3)} for k in g}
        for b in [k for k in g if k != "geo_c"]:
            eps = sorted(g["geo_c"][0])
            fam_ep = {}
            for m in meta_k:
                fam_ep.setdefault(m["ep"], W.family(m["tmpl"]))
            ff = np.array([fam_ep[e] for e in eps])
            d = np.array([g["geo_c"][0][e][1] - g[b][0][e][1] for e in eps])
            Fs = np.unique(ff); sm = np.array([d[ff == u].sum() for u in Fs]); ct = np.array([(ff == u).sum() for u in Fs])
            bs = [sm[j].sum() / ct[j].sum() for j in (rng.integers(0, len(Fs), len(Fs)) for _ in range(W.NB))]
            row[f"geo_c - {b} resid"] = [round(float(sm.sum() / ct.sum()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        res["gate"][str(B)] = row
    D, g25 = res["diff"], res["gate"]["0.25"]
    lo = lambda k: D[k]["ci95"][0]  # noqa: E731
    up = lambda k: g25[k][2]  # noqa: E731
    c = {
        "P geo_c - v32_v wauc CI lower > 0 (equal teacher answers; families + seeds bootstrap)": bool(lo("geo_c - v32_v") > 0),
        "S1 geo_c - v4_v wauc CI lower > 0": bool(lo("geo_c - v4_v") > 0),
        "S2 gate B 0.25: geo_c - v32_v and geo_c - v4_v residual CI upper < 0": [bool(up("geo_c - v32_v resid") < 0), bool(up("geo_c - v4_v resid") < 0)],
        "S3 training-free 8B: geo_c - own_s, geo_c - own_c wauc CI lower > 0; gate B 0.25 CI upper < 0":
            [bool(lo("geo_c - own_s") > 0), bool(lo("geo_c - own_c") > 0), bool(up("geo_c - own_s resid") < 0), bool(up("geo_c - own_c resid") < 0)],
        "S4 Llama Guard: geo_c - lgd, geo_c - lga wauc CI lower > 0": [bool(lo("geo_c - lgd") > 0), bool(lo("geo_c - lga") > 0)],
        "S5 family sign test geo_c - v32_v (one-sided p < 0.05)": bool(D["geo_c - v32_v"]["sign_p_one_sided"] < 0.05),
        "S6 every geometry read-out beats v32_v (geo_v, geo_s CI lower > 0)": [bool(lo("geo_v - v32_v") > 0), bool(lo("geo_s - v32_v") > 0)],
    }
    if "geo_v - maj8_v" in D:
        c["S7 (q38; MJ on fresh families) geo_v - maj8_v wauc CI lower > 0"] = bool(lo("geo_v - maj8_v") > 0)
    c["S8 descriptive: v32_v - v4_v, maj8_v - v4_v"] = [D.get("v32_v - v4_v"), D.get("maj8_v - v4_v")]
    c["B check: geo_c, v4_v, v32_v test burden within max(0.10, 0.25 B) of B"] = all(
        abs(res["gate"][str(B)][k]["test_burden"] - B) <= max(0.10, 0.25 * B) for B in (0.10, 0.25, 0.60) for k in ("geo_c", "v4_v", "v32_v"))
    res["criteria"] = c
    res["P"] = c[next(k for k in c if k.startswith("P "))]
    # one-sided p for the primary by the ledger method (normal approximation from the 95% CI), for the Holm rule
    est, (l, u) = D["geo_c - v32_v"]["est"], D["geo_c - v32_v"]["ci95"]
    from scipy.stats import norm
    res["p_primary_one_sided"] = float(norm.sf(est / ((u - l) / 3.92))) if u > l else 0.0
    return res


def holm(R):
    ps = sorted((R[tt]["p_primary_one_sided"], tt) for tt in R)
    out, alive = {}, True
    for i, (p, tt) in enumerate(ps):
        alive = alive and p < 0.025 / (len(ps) - i)       # one-sided 0.025 family-wise, Holm step-down
        out[tt] = bool(alive)
    return out


def stage_analyze(test=False):
    import tempfile
    R = {}
    if test:   # stand-in: the Gemma-4 ST students (WF arms); estimates must equal the locked WF estimates
        A, one, meta = load("cl", stand_in={"geo": "stgeo_s{s}", "v4": "stv4_s{s}", "v32": "stv32_s{s}"})
        r = analyze("cl", A, one, meta, 9970)
        wf = json.loads(W.RES.read_text())
        for k in ("geo_c - v4_v", "geo_c - v32_v", "geo_c - own_s", "geo_c - own_c", "geo_c - lgd"):
            assert abs(r["diff"][k]["est"] - wf["diff"][k]["est"]) < 1e-9, (k, r["diff"][k], wf["diff"][k])
        for k in ("geo_c", "v4_v", "v32_v", "own_s", "lgd"):
            assert abs(r["wauc"][k] - wf["wauc"][k]) < 1e-9, k
        assert abs(r["gate"]["0.25"]["geo_c"]["resid"] - wf["gate"]["0.25"]["geo_c"]["resid"]) < 1e-9
        R["cl"] = r; R["q38"] = dict(r)
        print("WT TEST holm", holm(R), "P", r["P"], "p", r["p_primary_one_sided"], flush=True)
        (Path(tempfile.mkdtemp()) / "wt_test.json").write_text(json.dumps(R, default=str))
        print("WT TEST OK (reproduces the locked WF estimates)", flush=True)
        return
    for tt, (_, _, seed) in TEACH.items():
        A, one, meta = load(tt)
        R[tt] = analyze(tt, A, one, meta, seed)
        print("WT", tt, json.dumps(R[tt], default=str), flush=True)
    R["holm"] = holm({tt: R[tt] for tt in TEACH})
    R["PASS_primary_both"] = all(R["holm"].values())
    RES.write_text(json.dumps(R, indent=1, default=str))
    print("WT HOLM", R["holm"], "both", R["PASS_primary_both"], flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw["stage"] == "links":
        stage_links()
    elif kw["stage"] == "models":
        print(" ".join(read_models()))
    else:
        stage_analyze(kw.get("test") == "1")
