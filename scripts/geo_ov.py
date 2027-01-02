#!/usr/bin/env python
"""OV (README "OV plan"): does it matter that the agent trains on its OWN calls? GeoOPD with the final trainer (geo_wp.py, arm ga, unchanged) for Qwen3-8B, trained on the calls of ANOTHER agent (Llama-3.1-8B) in the same tasks: 2,000 of its calls and the same 1,500 TS-Bench rows, same teacher, questions, number of answers, settings and seeds.
The training data are those of the OPA lock (published hashes). Partner: the GeoOPD students of the final test, trained on Qwen3-8B's own calls.
python geo_ov.py check | train tt=gm|qw seed= | read tt= seed= | readfh tt= seed= | score | dry"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ag2 as A  # noqa: E402
import geo_wp as W  # noqa: E402
S5, G, SET = W.S5, W.G, W.SET; assert S5 is A.S5 and G is A.G; R0 = Path("/home/arya/geodistill/results"); RES = R0 / "geo_ov.json"; HASH = {"gm": "be2218cc5a8e05b5", "qw": "e87f3f5cebace720"}
ORIG_F, ORIG_R = A.ORIG_FOLDER, A.ORIG_RFILE


def on():
    A.setup("qwen3_8b", "llama31_8b"); assert S5.folder("gm", "ga").name == "gemma4_1w_ag2q8_fromll_s5ga"


def check():
    on(); S5.patch(); S5.use(SET)
    for tt, h in HASH.items(): f = S5.folder(tt, "g5") / "g3c_data.json"; assert hashlib.sha256(f.read_bytes()).hexdigest()[:16] == h, f; D = json.loads(f.read_text()); assert D["hp"]["ag2_src"] == "llama31_8b" and D["hp"]["s5_slots"] == SET and len(D["train"]["0"]) == 3500
    R = G.Render(G.variant()); k = [k for k in D["train"]["0"] if not k.startswith("tsb:")][:6] + [k for k in D["train"]["0"] if k.startswith("tsb:")][:2]
    for x in k: c = D["calls"][x]; p = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"]); assert len(p) == 4 and c["name"] in p[0]
    print("OV CHECK ok: data, 4 questions per call, prompts of the other agent's calls", "qwen" in R.path.lower(), len(p[0]), flush=True)


def score(dry):
    """own minus other, three seeds, the same read-out (mean of the four questions) for both. (1) development rows, metric of the final test; (2) AUC on the 85 families of FH"""
    import geo_fin as F
    import geo_fk as FK
    o = {}; S5.folder = lambda tt, arm: ORIG_F(tt, "ga") if arm == "ga" or dry else A.C.folder(tt, "ag2q8_fromll_s5ga"); S5.rfile = lambda tt, arm, s, su: ORIG_R(tt, arm, s, su) if tt == "own" else S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"; F.OWN.update({"ga": SET, "gx": SET}); P, Q = {}, {}
    for tt in HASH:
        B, st, n, ok = F.prepare({"teachers": {tt: ["ga", "gx"]}, "seeds": [0, 1, 2], "readout": {}}, True, False); D = st.draws(F.NB, np.random.default_rng(9700)); f = {a: F.fits(B, st, tt, a, [0, 1, 2], SET, n) for a in ("ga", "gx")}; p, d = ({a: F.mean(st, f[a], *w) for a in f} for w in (st.ones(), D)); P[tt] = {k: (float(p["ga"][k][0] - p["gx"][k][0]), d["ga"][k] - d["gx"][k], float(p["ga"][k][0]), float(p["gx"][k][0])) for k in ("total", "FE", "TSB")}
    FK.PART["ov"] = ("gm", "qw"); FK.ARMS.update(gm=("ga", "gx"), qw=("ga", "gx")); bl = FK.blocks; FK.blocks = lambda w: {k: v for k, v in bl("used").items() if k == "fh"}; x = FK.Data("used", "ov"); val = lambda t, a: np.mean([x.auc(FK.val(v, SET)) for v in x.seeds(t, a)], 0)  # noqa: E731
    for tt in HASH: u, v = val(tt, "ga"), val(tt, "gx"); Q[tt] = (float(u[0] - v[0]), (u - v)[1:], float(u[0]), float(v[0]))
    for nm, g in [("development, " + k, {t: P[t][k] for t in P}) for k in ("total", "FE", "TSB")] + [("new families (FH), AUC", Q)]: o[nm] = {**{t: {"own calls": round(v[2], 4), "other agent's calls": round(v[3], 4), "difference": W_both(v[0], v[1])} for t, v in g.items()}, "mean": W_both(np.mean([v[0] for v in g.values()]), np.mean([v[1] for v in g.values()], 0))}; print("OV", nm, json.dumps(o[nm]), flush=True)
    o["own calls help"] = o["development, total"]["mean"][1] > 0; print("OV own calls help:", o["own calls help"], "(dry)" if dry else "", flush=True)
    if dry: assert o["development, total"]["mean"][0] == 0 and not o["own calls help"]
    else: assert not RES.exists(); RES.write_text(json.dumps(o, indent=1))


def W_both(x, b): l, h = np.percentile(b, [2.5, 97.5]); return [round(float(v), 4) for v in (x, min(l, 2 * x - h), max(h, 2 * x - l))]


if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "check": check()
    elif s_ == "train": on(); W.train(kw["tt"], "ga", int(kw["seed"]), False)
    elif s_ == "read": on(); S5.stage_read(kw["tt"], "ga", int(kw["seed"]), S5.SUITES)
    elif s_ == "readfh": import geo_fh as H; on(); H.read(kw["tt"], "ga", int(kw["seed"]))
    elif s_ in ("score", "dry"): score(s_ == "dry")
    else: raise SystemExit("unknown stage")
