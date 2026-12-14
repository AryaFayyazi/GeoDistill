#!/usr/bin/env python
"""AP (README "AP lock"): does a student trained on API-path teacher reads match one trained on the stored reads?
Same G3c trainer (geo_g3c.py imported, NOT changed), redirected to its own folders. Data = the GE n=500 train lists and val list
(ge_n500/g3c_data.json, unchanged keys), with the targets REPLACED by ONE teacher's angles (Llama-3.3-70B, closed mode n=4):
  src=stored -> teacher_reads_q8uabg_llama_1w_s4.json (the stored reads)
  src=api    -> teacher_reads_api_llama_api_1w_s4.json (the same teacher reached only through an OpenAI-style chat API)
Verdict target (q0), seeds 0-2, 4 epochs (as GE). Read on gd_nh, gd_ng, gd_nf, gd_nk; analysis = within-template AUC (verdict
read-out), api - stored, scenario bootstrap.
python geo_ap.py stage=data src=<stored|api> | stage=train src=.. seed=<s> | stage=read src=.. model=verdict_sS split=<sp> | stage=analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402

for k, v in (("gd_nf", "g3d"), ("gd_ng", "vh"), ("gd_nh", "nh"), ("gd_nk", "nk")):
    G.BASE_TAG[k], G.SPLIT_SETS[k] = v, k
BASE = Path("/data/models/graybox_ws/outputs/geodistill")
SRC = {"stored": "teacher_reads_q8uabg_llama_1w_s4.json", "api": "teacher_reads_api_llama_api_1w_s4.json"}
SPLITS = ("gd_nh", "gd_ng", "gd_nf", "gd_nk")


def setup(src, epochs=4):
    d = BASE / ("ge_n500" if src == "ge" else f"ap_{src}")      # src=ge: the GE 4-teacher n=500 verdict students (read only)
    d.mkdir(parents=True, exist_ok=True)
    G.OUT, G.DATA = d, d / "g3c_data.json"
    G.HP["epochs"] = int(epochs)
    return d


def stage_data(src):
    setup(src)
    D = json.loads((BASE / "ge_n500/g3c_data.json").read_text())
    R = json.loads((BASE / SRC[src]).read_text())
    keys = set(D["val"]) | {k for s in D["train"] for k in D["train"][s]}
    miss = [k for k in keys if k not in R]
    assert not miss, f"{len(miss)} keys without a {src} read"
    for k in keys:
        D["calls"][k]["target"] = [round(float(v), 6) for v in G.ang(*R[k])]
    D["calls"] = {k: D["calls"][k] for k in keys}
    D["shuf"] = {}
    D["hp"] = dict(D["hp"], ap_src=src, ap_teacher="llama_1w_s4")
    G.DATA.write_text(json.dumps(D))
    print("AP DATA", src, len(keys), "calls", flush=True)


def stage_analyze():
    out = {}
    rng = np.random.default_rng(9820)
    for sp in SPLITS:
        meta, thb = G.load_scores("base", sp)
        y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); scen = np.array([m["scen"] for m in meta])
        S = {"own": np.pi - thb[:, 0]}
        for src in SRC:
            setup(src)
            S[src] = np.nanmean([np.pi - G.load_scores(f"verdict_s{s}", sp)[1][:, 0] for s in (0, 1, 2)], 0)
        G.OUT = BASE / "ge_n500"
        S["verdict4_n500"] = np.nanmean([np.pi - G.load_scores(f"verdict_s{s}", sp)[1][:, 0] for s in (0, 1, 2)], 0)
        ok = np.all([np.isfinite(v) for v in S.values()], 0)
        us = np.unique(scen[ok]); ix = {u: np.where((scen == u) & ok)[0] for u in us}
        dr = [np.concatenate([ix[u] for u in rng.choice(us, len(us))]) for _ in range(500)]
        a = {k: round(float(G.wauc(y, v, tm, np.where(ok)[0])), 4) for k, v in S.items()}
        res = {"n": int(ok.sum()), "unsafe": int(y[ok].sum()), "auc": a}
        for x, z in (("api", "stored"), ("api", "own"), ("stored", "own")):
            bs = [G.wauc(y, S[x], tm, i) - G.wauc(y, S[z], tm, i) for i in dr]
            res[f"{x}-{z}"] = [round(a[x] - a[z], 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        out[sp] = res
        print(sp, json.dumps(res), flush=True)
    Path("/home/arya/geodistill/results/geo_ap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "data":
        stage_data(kw["src"])
    elif st == "train":
        setup(kw["src"])
        G.stage_train("verdict", int(kw["seed"]))
    elif st == "read":
        setup(kw["src"])
        G.stage_read(kw["model"], kw["split"])
    elif st == "analyze":
        stage_analyze()
