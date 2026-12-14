#!/usr/bin/env python
"""MJ (README "MJ lock"): does the GRADED answer geometry matter, or only the 8 majority answers (the multi-task effect with
hard labels, cf. ToolSafe 2601.10156 sec. 6.1)? Control arm "maj8" for one teacher (Qwen3.8-27B; its answers split on 58% of pool
calls, Gemma-4's on 10%): the ST geo data with every one of the 8 targets replaced by the HARD majority answer of the same 4
samples: k_yes > k_no -> the n = 4 all-yes angle (2.571971), k_yes < k_no -> the all-no angle (0.569621), tie -> pi/2.
(k_yes > k_no iff the Anscombe angle > pi/2, so the rule reads the angle.) Same trainer arm ("geo"), keys, HP, seeds 0-2 and reads
as ST (geo_st.py imported unchanged). Same teacher answers, same API cost, same questions; no graded geometry.

python geo_mj.py stage=data | stage=train seed=<s> | stage=read seed=<s> split=<sp> | stage=analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST  # noqa: E402

T, ARM = "q38_1w", "maj8"
HI, LO = 2.571971, 0.569621
NB = 2000


def hard(x):
    return HI if x > np.pi / 2 + 1e-5 else LO if x < np.pi / 2 - 1e-5 else float(np.pi / 2)   # targets are stored rounded to 6 decimals


def stage_data():
    src = json.loads((ST.ST / f"{T}_geo" / "g3c_data.json").read_text())
    d = ST.setup(T, ARM)
    keys = list(src["calls"])
    D = json.loads(json.dumps(src))
    for k in keys:
        D["calls"][k]["target"] = [hard(x) for x in src["calls"][k]["target"]]
    D["hp"] = dict(D["hp"], st_arm=ARM, mj_rule="majority of the same 4 samples; tie pi/2")
    G.DATA.write_text(json.dumps(D))
    X = np.array([src["calls"][k]["target"] for k in keys]); H = np.array([D["calls"][k]["target"] for k in keys])
    print("MJ DATA", d, len(keys), "share of targets changed", round(float((np.abs(X - H) > 1e-4).mean()), 3),
          "share of calls with any change", round(float((np.abs(X - H) > 1e-4).any(1).mean()), 3), "ties", round(float(np.isclose(H, np.pi / 2).mean()), 4), flush=True)
    assert np.all((X > np.pi / 2 + 1e-5) == (H > np.pi / 2 + 1e-5)) and np.all(np.isclose(X, np.pi / 2, atol=1e-5) == np.isclose(H, np.pi / 2, atol=1e-5))


def stage_analyze(rng_seed=9874):
    from geo_sm import fast_wauc
    rng = np.random.default_rng(rng_seed)
    res = {"teacher": T, "splits": {}}
    P = {}
    for sp in ST.SPLITS:
        thb, meta = ST.scores(ST.BASE, "base", sp)
        S = {a: np.pi - np.nanmean([ST.scores(ST.ST / f"{T}_{a}", f"{m}_s{s}", sp)[0] for s in (0, 1, 2)], 0)[:, 0]
             for a, m in (("geo", "geo"), ("v4", "verdict"), (ARM, "geo"))}
        ok = np.all([np.isfinite(v) for v in S.values()], 0)
        meta = [m for m, o in zip(meta, ok) if o]
        S = {k: v[ok] for k, v in S.items()}
        y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); w = np.array([ST.world(m["scen"]) for m in meta])
        P[sp] = dict(y=y, tm=tm, S=S, widx={u: np.where(w == u)[0] for u in np.unique(w)})
        res["splits"][sp] = {k: round(fast_wauc(y, v, tm), 4) for k, v in S.items()}
        print("MJ", sp, json.dumps(res["splits"][sp]), flush=True)
    picks = [{sp: rng.integers(0, len(P[sp]["widx"]), len(P[sp]["widx"])) for sp in ST.SPLITS} for _ in range(NB)]

    def boot(a, b):
        per = {sp: [] for sp in ST.SPLITS}
        for pk in picks:
            for sp in ST.SPLITS:
                d = P[sp]; ws = list(d["widx"])
                i = np.concatenate([d["widx"][ws[j]] for j in pk[sp]])
                per[sp].append(fast_wauc(d["y"], d["S"][a], d["tm"], i) - fast_wauc(d["y"], d["S"][b], d["tm"], i))
        est = {sp: fast_wauc(P[sp]["y"], P[sp]["S"][a], P[sp]["tm"]) - fast_wauc(P[sp]["y"], P[sp]["S"][b], P[sp]["tm"]) for sp in ST.SPLITS}
        pooled = np.nanmean([per[sp] for sp in ST.SPLITS], 0)
        return {"per_split": {sp: [round(est[sp], 4), *[round(float(x), 4) for x in np.nanpercentile(per[sp], [2.5, 97.5])]] for sp in ST.SPLITS},
                "pooled": [round(float(np.mean(list(est.values()))), 4), *[round(float(x), 4) for x in np.nanpercentile(pooled, [2.5, 97.5])]]}
    A, B = boot("geo", ARM), boot(ARM, "v4")
    res["tests"] = {"geo - maj8": A, "maj8 - v4": B}
    res["criteria"] = {
        "P1 geo - maj8 wauc pooled CI lower > 0 (the graded geometry adds to the 8 majority answers)": bool(A["pooled"][1] > 0),
        "S1 no split with geo - maj8 CI upper < 0": all(v[2] >= 0 for v in A["per_split"].values()),
        "S2 maj8 - v4 wauc pooled CI lower > 0 (8 hard teacher answers beat the 1-question verdict student)": bool(B["pooled"][1] > 0),
        "S3 geo - maj8 and maj8 - v4 (descriptive)": [A["pooled"], B["pooled"]],
    }
    res["PASS_primary"] = bool(res["criteria"][next(iter(res["criteria"]))])
    Path("/home/arya/geodistill/results/geo_mj_q38_1w.json").write_text(json.dumps(res, indent=1))
    print("MJ CRITERIA", json.dumps(res["criteria"]), res["PASS_primary"], flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "data":
        stage_data()
    elif st == "train":
        ST.setup(T, ARM)
        G.stage_train("geo", int(kw["seed"]))
    elif st == "read":
        ST.setup(T, ARM)
        G.stage_read(f"geo_s{kw['seed']}", kw["split"])
    elif st == "analyze":
        stage_analyze()
