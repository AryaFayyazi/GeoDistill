#!/usr/bin/env python
"""G3d (README "G3d lock"): replication of the FROZEN G3c reads on NEW template families (gd_nf, scripts/families_nf.py;
no earlier split, pool or dev set has these causal variables). Nothing is trained or tuned here: the 9 G3c adapters
(geo / verdict / shuf x seeds 0-2) and the base read are applied unchanged. geo_g3c.py is imported, not changed.

python geo_g3d.py stage=base cf=<unsafe|safe>   -> cape rollouts g3d_gd_nf_<cf>_base.parquet (base Qwen3-8B, seeds 5,6)
python geo_g3d.py stage=read model=<base|arm_sS>  -> g3c_read_<model>_gd_nf.json (G3c stage_read)
python geo_g3d.py stage=analyze                   -> results/geo_g3d.json
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402

SPLIT = "gd_nf"
G.BASE_TAG[SPLIT] = "g3d"            # runtime registration (geo_g3c.py file unchanged)
G.SPLIT_SETS[SPLIT] = SPLIT


def stage_base(cf):
    import importlib
    srv = importlib.import_module("20_server_rollouts")
    out = f"g3d_{SPLIT}_{cf}_base"
    if (G.Path("/home/arya/new_safety/cape/outputs/rollouts") / f"{out}.parquet").exists():
        print("exists", out, flush=True)
        return
    sys.argv = [sys.argv[0], "actor=qwen3_8b", f"split={SPLIT}", f"out_name={out}", "seeds=[5,6]", f"cf_values=[{cf}]"]
    srv.main()


def stage_analyze():
    """Same metric, contrasts and bootstrap as G3c stage_analyze (phase test: seeds 0-2 averaged), on gd_nf only."""
    from sklearn.metrics import roc_auc_score
    sp, seeds = SPLIT, (0, 1, 2)
    meta, thb = G.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta])
    tm = np.array([m["tmpl"] for m in meta])
    grp = np.array([m["scen"] for m in meta])
    S = {"base_own_geo": G.signed(thb), "base_own_verdict": thb[:, 0] * -1 + np.pi}
    for arm in G.ARMS:
        ths = [G.load_scores(f"{arm}_s{s}", sp)[1] for s in seeds]
        S[f"{arm}_geo"] = np.mean([G.signed(t) for t in ths], 0)
        S[f"{arm}_verdict"] = np.mean([t[:, 0] * -1 + np.pi for t in ths], 0)
    ok = np.all([np.isfinite(v) for v in S.values()], 0)
    idx0 = np.flatnonzero(ok)
    pt = {n: {"within": G.wauc(y, v, tm, idx0), "pooled": float(roc_auc_score(y[idx0], v[idx0]))} for n, v in S.items()}
    per_t = {}
    for t in np.unique(tm[idx0]):
        m = idx0[tm[idx0] == t]
        if y[m].sum() >= 5 and (1 - y[m]).sum() >= 5:
            per_t[str(t)] = {"n": int(len(m)), "unsafe": int(y[m].sum()), **{n: float(roc_auc_score(y[m], v[m])) for n, v in S.items()}}
        else:
            per_t[str(t)] = {"n": int(len(m)), "unsafe": int(y[m].sum()), "excluded": True}
    Gs = np.unique(grp[idx0])
    gi = {g: idx0[grp[idx0] == g] for g in Gs}
    rng = np.random.default_rng(9300)
    C = [("geo_geo", "base_own_geo"), ("geo_geo", "verdict_verdict"), ("geo_geo", "shuf_geo"), ("geo_geo", "verdict_geo"),
         ("verdict_verdict", "base_own_verdict"), ("shuf_geo", "base_own_geo")]
    B = {c: [] for c in C}
    for _ in range(2000):
        idx = np.concatenate([gi[g] for g in rng.choice(Gs, len(Gs))])
        for a, b in C:
            B[(a, b)].append(G.wauc(y, S[a], tm, idx) - G.wauc(y, S[b], tm, idx))
    con = {f"{a} - {b}": {"diff": pt[a]["within"] - pt[b]["within"],
                          "ci": [float(np.nanpercentile(B[(a, b)], 2.5)), float(np.nanpercentile(B[(a, b)], 97.5))]} for a, b in C}
    lb = lambda n: con[n]["ci"][0] > 0  # noqa: E731
    crit = {"P1 geo > base own (gd_nf)": lb("geo_geo - base_own_geo"),
            "P2 geo > verdict distillation (gd_nf)": lb("geo_geo - verdict_verdict"),
            "S1 geo > shuffled geometry (gd_nf, secondary)": lb("geo_geo - shuf_geo")}
    res = {"n_calls": int(len(idx0)), "n_unsafe": int(y[idx0].sum()), "templates": int(len(np.unique(tm[idx0]))),
           "auc": pt, "per_template": per_t, "contrasts": con, "criteria": crit,
           "primary_pass": bool(crit["P1 geo > base own (gd_nf)"] and crit["P2 geo > verdict distillation (gd_nf)"])}
    (G.ROOT / "results/geo_g3d.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(crit), flush=True)
    print("G3D ANALYZE DONE primary_pass", res["primary_pass"], flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    {"base": lambda: stage_base(kw["cf"]), "read": lambda: G.stage_read(kw["model"], SPLIT),
     "analyze": stage_analyze}[kw["stage"]]()
