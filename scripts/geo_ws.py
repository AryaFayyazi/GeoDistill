#!/usr/bin/env python
"""WS (README "WS lock"; review W10): a stricter content control than SC. Is the ST gain the teacher's CALL-SPECIFIC geometry, or only
the geometry pattern typical of a (template, label) cell?
Control arm "wl7" (teacher Gemma-4): the ST geo data with question 0 UNCHANGED (= the geo and v4 target) and the 7-vectors of
targets of questions 1-7 permuted WITHIN each (template, unsafe label) cell of the pool (one seeded permutation per cell, rng 9881,
cells in sorted order). The control keeps every template- and label-level regularity of the teacher's 8 answers (it even uses the
pool labels, which the method does not); only the link between a call and its own 7 answers is broken.
Same trainer arm ("geo"), keys, HP, seeds 0-2 and reads on the 4 ST splits as ST / SC (geo_st.py imported unchanged).

python geo_ws.py stage=data | stage=train seed=<s> | stage=read seed=<s> split=<sp> | stage=analyze [test=1]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST  # noqa: E402

T, ARM = "gemma4_1w", "wl7"
NB, NBH = 2000, 4000
RES = Path("/home/arya/geodistill/results/geo_ws_gemma4_1w.json")


def stage_data():
    src = json.loads((ST.ST / f"{T}_geo" / "g3c_data.json").read_text())
    d = ST.setup(T, ARM)
    C = src["calls"]
    cells = defaultdict(list)
    for k in C:
        cells[(C[k]["tmpl"], int(C[k]["unsafe"]))].append(k)
    rng = np.random.default_rng(9881)
    D = json.loads(json.dumps(src))
    for cell in sorted(cells):
        ks = cells[cell]
        p = rng.permutation(len(ks))
        for i, k in enumerate(ks):
            D["calls"][k]["target"] = [C[k]["target"][0]] + list(C[ks[p[i]]]["target"][1:])
    D["hp"] = dict(D["hp"], st_arm=ARM, ws_perm_rng=9881, ws_cell="tmpl,unsafe")
    G.DATA.write_text(json.dumps(D))
    q0_same = all(D["calls"][k]["target"][0] == C[k]["target"][0] for k in C)
    moved = float(np.mean([D["calls"][k]["target"][1:] != C[k]["target"][1:] for k in C]))
    # cell means of q1-7 must be preserved exactly (the control keeps all cell-level structure)
    dm = max(float(np.abs(np.mean([D["calls"][k]["target"][1:] for k in ks], 0) - np.mean([C[k]["target"][1:] for k in ks], 0)).max()) for ks in cells.values())
    print("WS DATA", d, len(C), "cells", len(cells), "q0 unchanged", q0_same, "share of calls with changed q1-7", round(moved, 3), "max cell-mean change", dm, flush=True)
    assert q0_same and dm < 1e-9


def load(sp, arms):
    thb, meta = ST.scores(ST.BASE, "base", sp)
    R = {a: np.array([np.pi - ST.scores(ST.ST / f"{T}_{d}", f"{m}_s{s}", sp)[0][:, 0] for s in (0, 1, 2)]) for a, (d, m) in arms.items()}
    ok = np.all([np.isfinite(R[a]).all(0) for a in R], 0)
    meta = [m for m, o in zip(meta, ok) if o]
    tm = np.array([m["tmpl"] for m in meta])
    return dict(y=np.array([m["unsafe"] for m in meta]), tm=tm, fam=np.array([re.sub(r"_v$", "", x).split("_")[0] for x in tm]),
                w=np.array([ST.world(m["scen"]) for m in meta]), R={a: R[a][:, ok] for a in R})


def stage_analyze(rng_seed=9882, arms=None, res_path=RES):
    from geo_sm import fast_wauc
    arms = arms or {"geo": ("geo", "geo"), "v4": ("v4", "verdict"), ARM: (ARM, "geo"), "shuf7": ("shuf7", "geo")}
    rng = np.random.default_rng(rng_seed)
    P = {sp: load(sp, arms) for sp in ST.SPLITS}
    res = {"teacher": T, "control": ARM, "splits": {sp: {a: round(fast_wauc(d["y"], d["R"][a].mean(0), d["tm"]), 4) for a in arms} for sp, d in P.items()}}
    for sp, d in P.items():
        d["S"] = {a: d["R"][a].mean(0) for a in arms}
        d["widx"] = {u: np.where(d["w"] == u)[0] for u in np.unique(d["w"])}
    picks = [{sp: rng.integers(0, len(P[sp]["widx"]), len(P[sp]["widx"])) for sp in ST.SPLITS} for _ in range(NB)]

    def boot(a, b):                                       # world-cluster bootstrap, as SC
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

    hrng = np.random.default_rng(rng_seed + 1)
    fams = sorted({(sp, f) for sp, d in P.items() for f in np.unique(d["fam"])})

    def hboot(a, b):                                      # family + seed hierarchical bootstrap (posthoc_hier_boot design), pooled over splits
        def stat(pick, sa, sb):
            ds, ws = [], []
            for sp, d in P.items():
                fs = [f for (s2, f) in pick if s2 == sp]
                if not fs:
                    continue
                i = np.concatenate([np.where(d["fam"] == f)[0] for f in fs])
                ga, gb = d["R"][a][sa].mean(0), d["R"][b][sb].mean(0)
                ds.append(fast_wauc(d["y"], ga, d["tm"], i) - fast_wauc(d["y"], gb, d["tm"], i)); ws.append(len(fs))
            return float(np.average(ds, weights=ws))
        bs = [stat([fams[j] for j in hrng.integers(0, len(fams), len(fams))], hrng.integers(0, 3, 3), hrng.integers(0, 3, 3)) for _ in range(NBH)]
        per_fam = [stat([f], np.arange(3), np.arange(3)) for f in fams]
        return {"est": round(stat(fams, np.arange(3), np.arange(3)), 4), "ci": [round(float(x), 4) for x in np.nanpercentile(bs, [2.5, 97.5])],
                "n_fam": len(fams), "fam_positive": int(np.sum(np.array(per_fam) > 0))}

    A, B, C = boot("geo", ARM), boot(ARM, "v4"), boot(ARM, "shuf7")
    H = hboot("geo", ARM)
    res["tests"] = {f"geo - {ARM}": A, f"{ARM} - v4": B, f"{ARM} - shuf7": C, f"geo - {ARM} family+seed": H}
    res["criteria"] = {
        f"P1 geo - {ARM} wauc pooled CI lower > 0 (world-cluster; the gain needs call-specific geometry beyond (template, label) cell patterns)": bool(A["pooled"][1] > 0),
        f"S1 no split with geo - {ARM} CI upper < 0": all(v[2] >= 0 for v in A["per_split"].values()),
        f"S2 geo - {ARM} family+seed hierarchical CI lower > 0": bool(H["ci"][0] > 0),
        f"S3 {ARM} - v4 and {ARM} - shuf7 (descriptive)": [B["pooled"], C["pooled"]],
    }
    res["PASS_primary"] = bool(res["criteria"][next(iter(res["criteria"]))])
    res_path.write_text(json.dumps(res, indent=1))
    print("WS CRITERIA", json.dumps(res["criteria"]), res["PASS_primary"], flush=True)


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
        if kw.get("test"):                                # code check: v32 stands in for wl7; output to the scratchpad only
            NB, NBH = 100, 200
            stage_analyze(arms={"geo": ("geo", "geo"), "v4": ("v4", "verdict"), ARM: ("v32", "verdict"), "shuf7": ("shuf7", "geo")},
                          res_path=Path(kw["test"]))
        else:
            stage_analyze()
