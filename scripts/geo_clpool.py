#!/usr/bin/env python
"""CLP (README "CLP plan"): the pooled-angle students for the two Claude teachers. They fill the two blank cells of the row "one pooled angle, same questions" in the validation table. Development data only; no API call.
tp = ONE number per call: pi minus the mean risk angle of the SAME stored Claude answers that the GeoOPD student learns from, over the questions of its read-out if that is a subset of its training questions, else over all of them; distilled on the verdict question, exactly as t3 / t5 (geo_s5t.py, geo_s5.py).
  cl (Haiku): the ten questions of design W2.   sn (Sonnet): checklist, premortem, harm list.
Trainer, settings, call lists, reader and suites are those of the published students. Seeds 0, 1, 2.
python geo_clpool.py data | check | train tt= seed= | read tt= seed= | score"""
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_s5h as H, geo_set as S, geo_ck as C, geo_g3c as G  # noqa: E401
s5 = H.S5(); C.TEACH["sn"] = "sonnet55_1w"; SRC = {"cl": "gw", "sn": "gs"}; W2 = [f"q{i}" for i in range(8)] + ["ck", "harm"]; Q = {"cl": W2, "sn": ["ck", "premortem", "harm"]}; SG = {n: s5.CQ[i][1] for i, n in enumerate(S.CAND)}
_s = s5.slots; s5.slots = lambda a: ["q0"] if a == "tp" else _s(a); SUITES = tuple(s5.SP) + ("tsb",)
def pooled(x, names, use): x = np.array(x, float); r = np.array([v if SG[q] > 0 else np.pi - v for v, q in zip(x, names)]); return float(np.pi - r[[names.index(q) for q in use]].mean())
def stage_data():
    g, t = (json.loads((s5.folder("cl", a) / "g3c_data.json").read_text()) for a in ("g5", "t5")); n = g["hp"]["s5_slots"]; d = max(abs(pooled(v["target"], n, n) - t["calls"][k]["target"][0]) for k, v in g["calls"].items()); assert d < 1e-5, d      # the same formula gives the stored pooled target of the first Haiku design
    for tt, a in SRC.items():
        D = json.loads((s5.folder(tt, a) / "g3c_data.json").read_text()); w = D["hp"]["s5_slots"]; assert set(Q[tt]) <= set(w), (w, Q[tt])
        for k in D["calls"]: D["calls"][k]["target"] = [round(pooled(D["calls"][k]["target"], w, Q[tt]), 6)]
        D["hp"] = dict(D["hp"], s5_arm="tp", s5_slots=["q0"], pooled=Q[tt]); f = s5.folder(tt, "tp") / "g3c_data.json"; assert not f.exists(), f; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(D)); x = np.array([v["target"][0] for v in D["calls"].values()]); assert np.isfinite(x).all(); print("CLP DATA", tt, Q[tt], "calls", len(x), "train", {k: len(v) for k, v in D["train"].items()}, "mean", x.mean().round(3), "sd", x.std().round(3), "formula check", d, flush=True)
def stage_check():
    """every training prompt and every item of the suites can be built on this machine"""
    s5.patch(); s5.use(["q0"]); R = G.Render(G.variant()); n = 0
    for tt in SRC:
        D = json.loads((s5.folder(tt, "tp") / "g3c_data.json").read_text())
        for k in list(D["calls"])[::40]: c = D["calls"][k]; assert R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])[0]; n += 1
    print("CLP CHECK ok: prompts", n, "| items", {su: len(s5.suite_items(su)) for su in SUITES}, flush=True)
def stage_score():
    import geo_fin as F, geo_eqro as E; R = Path("/home/arya/geodistill/results"); F.OWN.update({"tp": ["q0"], "gs": ["q4", "ck", "premortem", "harm"]}); m0 = F.method; F.method = lambda a: a == "gs" or m0(a); F.RES = R / "geo_clpool.json"; out = R / "geo_clpool_config.json"
    F.stage_config(["cl", "sn"], [["gw", "tp"], ["gs", "tp"]], [0, 1, 2], "four", out); F.stage_analyze(E.apply(F, out), True, False); z = json.loads((R / "geo_clpool_dev.json").read_text())
    old = json.loads((R / "geo_ct2_gate_s012.json").read_text())["scores"]["sn_gs"], json.loads((R / "geo_fin_dev.json").read_text())["score"]["cl_gw"]["total"]; print("CLP check, published GeoOPD scores", old, "now", z["score"]["sn_gs"]["total"], z["score"]["cl_gw"]["total"]); print("CLP SCORE", {k: (z["score"][k]["read-out"], z["score"][k]["total"]) for k in ("cl_tp", "sn_tp")}, {k: v["total"] for k, v in z["diff"].items() if "tp" in k}, flush=True)
if __name__ == "__main__":
    a, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if a == "train": s5.stage_train(kw["tt"], "tp", int(kw["seed"]), kw.get("test") == "1")
    elif a == "read": s5.stage_read(kw["tt"], "tp", int(kw["seed"]), SUITES)
    else: {"data": stage_data, "check": stage_check, "score": stage_score}[a]()
