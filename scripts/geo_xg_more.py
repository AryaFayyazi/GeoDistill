#!/usr/bin/env python
"""Fills the TS-Guard and AgentDoG columns of tab_main for the two teachers that were added after XG (gpt-oss 120B, Llama-3.3 70B).
Descriptive: same units, scores, read-out choices and bootstrap as geo_xg.py analyze; NOT part of XG's locked family of six comparisons.
-> results/geo_xg_more.json"""
import json, sys  # noqa: E401
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_xg as X  # noqa: E402
F, G = X.F, X.G; dev = json.loads(F.DEV.read_text()); v = json.loads(X.DEV.read_text())["tsg_choice"]
meta, own = G.load_scores("base", F.SPLIT); gd = {"tsg": X.load_read("tsg", v, F.SPLIT)[0], "dog": X.load_read("dog", "", F.SPLIT)[0]}; old = json.loads(X.RES.read_text()); fc = json.loads((X.RES.parent / "geo_fc.json").read_text()); out = {}
load = lambda tt: {(tt, a): [G.load_scores(F.model_name(tt, a, s), F.SPLIT)[1] for s in (0, 1, 2)] for a in ("geo", "v32")}  # noqa: E731
K = "P geo* - guard (Holm over all, one-sided 0.025)"
for tt in ("gm", "go", "ll"):                    # gm first: the published point estimates must come back
    X.TEACHERS = (tt,); r = X.analyze(load(tt), own, gd, meta, dev); assert r["n_calls"] == old["n_calls"] and r["n_dropped"] == 0
    assert abs(r["wauc"][f"{tt}_geo*"] - fc["wauc"][f"{tt}_geo*"]) < 1e-4 and all(abs(r["wauc"][g] - old["wauc"][g]) < 1e-9 for g in gd)
    c = {g: {k: r[K][f"{tt}: geo* - {g}"][k] for k in ("est", "ci95", "families_pos")} for g in gd}
    if tt == "gm":
        assert all(abs(c[g]["est"] - old[K][f"gm: geo* - {g}"]["est"]) < 1e-9 for g in gd); print("check: published Gemma-4 gains come back; intervals", {g: (c[g]["ci95"], old[K][f"gm: geo* - {g}"]["ci95"]) for g in gd}, flush=True)
    else: out[tt] = c; print(tt, r["readout_choice"], c, flush=True)
(X.RES.parent / "geo_xg_more.json").write_text(json.dumps(out, indent=1)); print("XG MORE DONE")
