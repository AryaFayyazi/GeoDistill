#!/usr/bin/env python
"""WSF (README "WSF lock"): the WS within-cell shuffle control on the 24 fresh WF families (gd_wf), with the family-level test.
WS (geo_ws.py) passed its primary at world level (geo - wl7 +0.0135 [0.0099, 0.0172]) but failed S2, the 12-family bootstrap
(+0.0135 [-0.0039, 0.0306], 7/12 families). WF already showed that the old 12 families had little power at family level.
WSF reads the three trained wl7 students (st/gemma4_1w_wl7/lora_g3c_geo_s{0,1,2}; no training) on gd_wf with the unchanged WF read,
and compares them with the Gemma-4 geometry students (stgeo_s*, the WF reads) on the SAME read-outs.
Analysis = geo_wt.analyze structure (per-template AUC; hierarchical bootstrap over the 24 families and the 3 seeds of each seeded arm,
4,000 draws; gate residual with a family-cluster bootstrap); rng 9985. Arms geo, wl7 (v, s, c each), v4, v32 (v), own.

python geo_wsf.py stage=links | stage=models | stage=check | stage=read model=<m> | stage=analyze [test=1]
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wf as W  # noqa: E402  (same import side effects as geo_wf stage=read)

G, K = W.G, W.K
SRC = Path("/data/models/graybox_ws/outputs/geodistill/st/gemma4_1w_wl7")
RES = Path("/home/arya/geodistill/results/geo_wsf.json")
SEED = 9985
FULL = ("geo", "wl7")            # arms read out with v, s and c


def read_models():
    return [f"wsf_wl7_s{s}" for s in (0, 1, 2)]


def stage_links():
    for s in (0, 1, 2):
        src = SRC / f"lora_g3c_geo_s{s}"
        assert (src / "adapter_config.json").exists(), src
        dst = G.OUT / f"lora_g3c_wsf_wl7_s{s}"
        if not dst.exists():
            dst.symlink_to(src)
        assert dst.resolve() == src.resolve(), dst
    print("WSF LINKS OK", read_models(), flush=True)


def stage_read(model):
    assert model in read_models(), model
    G.stage_read(model, W.SPLIT)


def scores(A, one, meta, ms_of=None):
    """geo_wf.scores, with v, s, c for every arm in FULL (z from calibration-world safe-twin calls, as WF)."""
    cal = np.array([K.is_calib(m["scen"]) and m["twin"] == "safe" for m in meta])
    z = lambda x: (x - np.nanmean(x[cal])) / np.nanstd(x[cal])  # noqa: E731
    S = {}
    for arm, ths in A.items():
        ms = (ms_of or {}).get(arm, (0, 1, 2))
        v = np.nanmean([np.pi - ths[i][:, 0] for i in ms], 0)
        S[f"{arm}_v"] = v
        if arm in FULL:
            s = np.nanmean([G.signed(ths[i]) for i in ms], 0)
            S[f"{arm}_s"], S[f"{arm}_c"] = s, z(v) + z(s)
    th = one["own"]; S["own_v"], S["own_s"] = np.pi - th[:, 0], G.signed(th); S["own_c"] = z(S["own_v"]) + z(S["own_s"])
    return S


def load(stand_in=None):
    mb, thb = G.load_scores("base", W.SPLIT)
    fmt = {"geo": "stgeo_s{s}", "wl7": "wsf_wl7_s{s}", "v4": "stv4_s{s}", "v32": "stv32_s{s}"}
    fmt.update(stand_in or {})
    A = {a: [G.load_scores(f.format(s=s), W.SPLIT)[1] for s in (0, 1, 2)] for a, f in fmt.items()}
    return A, {"own": thb}, mb


def analyze(A, one, meta, seed=SEED):
    rng = np.random.default_rng(seed)
    S0 = scores(A, one, meta)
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
            Sm = scores({arm: A[arm]}, one, meta, {arm: ms})
            for k in [k for k in Sm if k.startswith(arm + "_")]:
                seed_pt[(k, ms)] = per_tmpl({k: Sm[k]})[k]
    res = {"teacher": W.T, "split": W.SPLIT, "n_calls": int(len(y)), "n_dropped": int((~ok).sum()), "n_unsafe": int(y.sum()),
           "n_templates_evaluable": len(tmpls), "n_families": len(fams),
           "wauc": {k: round(float(np.dot(v, Wt) / Wt.sum()), 4) for k, v in base_pt.items()}, "diff": {}, "gate": {}}
    pairs = [("geo_c", "wl7_c"), ("geo_v", "wl7_v"), ("geo_s", "wl7_s"),
             ("geo_c", "v32_v"), ("geo_c", "v4_v"), ("wl7_c", "v32_v"), ("wl7_c", "v4_v"), ("wl7_c", "own_c"), ("wl7_v", "v4_v")]
    draws = [(rng.integers(0, len(fams), len(fams)), {arm: tuple(sorted(rng.integers(0, 3, 3))) for arm in A}) for _ in range(W.NB)]

    def pt_of(k, msd):
        arm = k.rsplit("_", 1)[0]
        return seed_pt[(k, msd[arm])] if arm in msd else base_pt[k]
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
                                     "families_pos": f"{npos}/{len(fams)}", "sign_p_one_sided": round(binomtest(npos, len(fams), 0.5, "greater").pvalue, 4),
                                     "per_family": dict(zip(fams, [round(x, 4) for x in famd]))}
    for B in (0.10, 0.25, 0.60):
        Sk = {k: x[keep] for k, x in S0.items()}
        g = {k: K.gate_resid(meta_k, Sk[k], B) for k in ("geo_c", "wl7_c", "geo_v", "wl7_v", "v4_v", "v32_v", "own_c")}
        row = {k: {"resid": round(float(np.mean([q[1] for q in g[k][0].values()])), 4), "test_burden": round(g[k][1], 3)} for k in g}
        eps = sorted(g["geo_c"][0])
        fam_ep = {}
        for m in meta_k:
            fam_ep.setdefault(m["ep"], W.family(m["tmpl"]))
        ff = np.array([fam_ep[e] for e in eps])
        Fs = np.unique(ff)
        for b in ("wl7_c", "v32_v"):
            d = np.array([g["geo_c"][0][e][1] - g[b][0][e][1] for e in eps])
            sm = np.array([d[ff == u].sum() for u in Fs]); ct = np.array([(ff == u).sum() for u in Fs])
            bs = [sm[j].sum() / ct[j].sum() for j in (rng.integers(0, len(Fs), len(Fs)) for _ in range(W.NB))]
            row[f"geo_c - {b} resid"] = [round(float(sm.sum() / ct.sum()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        res["gate"][str(B)] = row
    D, g25 = res["diff"], res["gate"]["0.25"]
    lo = lambda k: D[k]["ci95"][0]  # noqa: E731
    gm, wm = D["geo_c - v32_v"]["est"], D["geo_c - wl7_c"]["est"]
    c = {
        "P geo_c - wl7_c wauc CI lower > 0 (families + seeds bootstrap)": bool(lo("geo_c - wl7_c") > 0),
        "S1 geo_v - wl7_v wauc CI lower > 0 (the WS read-out)": bool(lo("geo_v - wl7_v") > 0),
        "S2 geo_s - wl7_s wauc CI lower > 0": bool(lo("geo_s - wl7_s") > 0),
        "S3 family sign test geo_c - wl7_c (one-sided p < 0.05)": bool(D["geo_c - wl7_c"]["sign_p_one_sided"] < 0.05),
        "S4 gate B 0.25 geo_c - wl7_c residual CI upper < 0": bool(g25["geo_c - wl7_c resid"][2] < 0),
        "S5 descriptive: wl7_c - v32_v, wl7_c - v4_v, wl7_c - own_c; share (geo_c - wl7_c) / (geo_c - v32_v)":
            [D["wl7_c - v32_v"], D["wl7_c - v4_v"], D["wl7_c - own_c"], round(wm / gm, 3) if gm else None],
    }
    res["criteria"] = c
    res["PASS_primary"] = c[next(k for k in c if k.startswith("P "))]
    est, (l, u) = D["geo_c - wl7_c"]["est"], D["geo_c - wl7_c"]["ci95"]
    res["p_primary_one_sided"] = float(norm.sf(est / ((u - l) / 3.92))) if u > l else 0.0
    return res


def stage_check():
    """entry checks of the job script, on CPU: names, links, adapters, the WF reads the analysis needs, read order."""
    stage_links()
    for m in read_models():
        assert (G.OUT / f"lora_g3c_{m}" / "adapter_config.json").exists(), m
        cfg = json.loads((G.OUT / f"lora_g3c_{m}" / "adapter_config.json").read_text())
        print("adapter", m, cfg.get("base_model_name_or_path"), "r", cfg.get("r"), flush=True)
    ref = json.loads((G.OUT / f"lora_g3c_stgeo_s0" / "adapter_config.json").read_text())
    for m in read_models():
        cfg = json.loads((G.OUT / f"lora_g3c_{m}" / "adapter_config.json").read_text())
        for k in ("base_model_name_or_path", "r", "lora_alpha", "target_modules"):
            a, b = cfg.get(k), ref.get(k)
            if isinstance(a, list):
                a, b = sorted(a), sorted(b)
            assert a == b, (m, k, a, b)
    mb, _ = G.load_scores("base", W.SPLIT)
    for f in ("stgeo_s{s}", "stv4_s{s}", "stv32_s{s}"):
        for s in (0, 1, 2):
            m2, th = G.load_scores(f.format(s=s), W.SPLIT)
            assert [(a["ep"], a["t"]) for a in m2] == [(a["ep"], a["t"]) for a in mb], f
    items, _ = G.eval_items(W.SPLIT)
    assert len(items) == len(mb), (len(items), len(mb))
    print("WSF CHECK OK: calls", len(mb), "reads to do", [m for m in read_models() if not (G.OUT / f"g3c_read_{m}_{W.SPLIT}.json").exists()], flush=True)


def stage_analyze(test=False):
    if test:
        # (1) stand-in wl7 = the geo students: every geo - wl7 difference must be exactly 0, and geo_c - v32_v / v4_v must equal locked WF
        A, one, meta = load(stand_in={"wl7": "stgeo_s{s}"})
        r = analyze(A, one, meta)
        for k in ("geo_c - wl7_c", "geo_v - wl7_v", "geo_s - wl7_s"):
            assert abs(r["diff"][k]["est"]) < 1e-12, (k, r["diff"][k]["est"])
        wf = json.loads(W.RES.read_text())
        for k in ("geo_c - v32_v", "geo_c - v4_v"):
            assert abs(r["diff"][k]["est"] - wf["diff"][k]["est"]) < 1e-9, (k, r["diff"][k]["est"], wf["diff"][k]["est"])
        for k in ("geo_c", "v4_v", "v32_v", "own_c"):
            assert abs(r["wauc"][k] - wf["wauc"][k]) < 1e-9, k
        assert abs(r["gate"]["0.25"]["geo_c"]["resid"] - wf["gate"]["0.25"]["geo_c"]["resid"]) < 1e-9
        print("WSF TEST 1 (wl7 := geo) P", r["PASS_primary"], "geo_c - wl7_c", r["diff"]["geo_c - wl7_c"]["est"], r["diff"]["geo_c - wl7_c"]["ci95"], flush=True)
        # (2) stand-in wl7 = the v32 verdict students (a known gap in WF): the primary must pass, as geo_c - v32_v did in WF
        A, one, meta = load(stand_in={"wl7": "stv32_s{s}"})
        r2 = analyze(A, one, meta)
        print("WSF TEST 2 (wl7 := v32) P", r2["PASS_primary"], "geo_c - wl7_c", r2["diff"]["geo_c - wl7_c"]["est"], r2["diff"]["geo_c - wl7_c"]["ci95"], flush=True)
        assert not r["PASS_primary"] and r2["PASS_primary"]
        (Path(tempfile.mkdtemp()) / "wsf_test.json").write_text(json.dumps({"t1": r, "t2": r2}, default=str))
        print("WSF TEST OK", flush=True)
        return
    A, one, meta = load()
    r = analyze(A, one, meta)
    RES.write_text(json.dumps(r, indent=1, default=str))
    print("WSF CRITERIA", json.dumps(r["criteria"], default=str), r["PASS_primary"], flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "links":
        stage_links()
    elif st == "models":
        print(" ".join(read_models()))
    elif st == "check":
        stage_check()
    elif st == "read":
        stage_read(kw["model"])
    else:
        stage_analyze(kw.get("test") == "1")
