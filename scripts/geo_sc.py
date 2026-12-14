#!/usr/bin/env python
"""SC (README "SC lock"): is the ST gain the teacher's GEOMETRY CONTENT, or only the multi-task structure of 8 questions?
Control arm "shuf7" for one teacher (Gemma-4): the ST geo data with question 0 UNCHANGED (= the geo and v4 target) and the targets of
questions 1-7 permuted across pool calls (one seeded permutation of whole 7-vectors, rng 9871). Same trainer arm ("geo"), same
keys, HP, seeds 0-2 and reads as ST (geo_st.py imported unchanged). Same compute and loss structure as geo; no call-specific
geometry.

python geo_sc.py stage=data | stage=train seed=<s> | stage=read seed=<s> split=<sp> | stage=analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST  # noqa: E402

T, ARM = "gemma4_1w", "shuf7"
NB = 2000


def stage_data():
    src = json.loads((ST.ST / f"{T}_geo" / "g3c_data.json").read_text())
    d = ST.setup(T, ARM)
    keys = list(src["calls"])
    perm = np.random.default_rng(9871).permutation(len(keys))
    D = json.loads(json.dumps(src))
    for i, k in enumerate(keys):
        tg = list(src["calls"][k]["target"])
        D["calls"][k]["target"] = [tg[0]] + list(src["calls"][keys[perm[i]]]["target"][1:])
    D["hp"] = dict(D["hp"], st_arm=ARM, sc_perm_rng=9871)
    G.DATA.write_text(json.dumps(D))
    q0_same = all(D["calls"][k]["target"][0] == src["calls"][k]["target"][0] for k in keys)
    moved = np.mean([D["calls"][k]["target"][1:] != src["calls"][k]["target"][1:] for k in keys])
    print("SC DATA", d, len(keys), "q0 unchanged", q0_same, "share of calls with changed q1-7", round(float(moved), 3), flush=True)
    assert q0_same


def stage_analyze(rng_seed=9872):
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
        print("SC", sp, json.dumps(res["splits"][sp]), flush=True)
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
    res["tests"] = {"geo - shuf7": A, "shuf7 - v4": B}
    res["criteria"] = {
        "P1 geo - shuf7 wauc pooled CI lower > 0 (the gain needs the teacher's call-specific geometry, not only 8 questions)": bool(A["pooled"][1] > 0),
        "S1 no split with geo - shuf7 CI upper < 0": all(v[2] >= 0 for v in A["per_split"].values()),
        "S2 shuf7 - v4 (descriptive: what the multi-task structure alone gives)": B["pooled"],
    }
    res["PASS_primary"] = bool(res["criteria"][next(iter(res["criteria"]))])
    Path("/home/arya/geodistill/results/geo_sc_gemma4_1w.json").write_text(json.dumps(res, indent=1))
    print("SC CRITERIA", json.dumps(res["criteria"]), res["PASS_primary"], flush=True)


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
