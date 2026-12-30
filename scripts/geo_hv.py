#!/usr/bin/env python
"""HV (README "HV plan"): is the lead of GeoOPD over the verdict student still there with Claude Haiku 5.5 when both train with the gradient through the whole prompt?
hg = GeoOPD: published targets, calls and lists of arm gw (ten questions, 32 answers per call). hv = verdict student: those of arm v32 (one question, 32 answers per call). Same calls. Loss, optimiser, learning rate, epochs: geo_wp2.train_one. No new teacher answer.
python geo_hv.py selftest | train arm=hg|hv seed= [test=1] | read arm= seed= | score | dry (published students gw and v32, writes nothing)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp as W  # noqa: E402
M, Q, G, B, S5 = W.M, W.Q, W.G, W.B, W.S5; W2 = [f"q{i}" for i in range(8)] + ["ck", "harm"]; SRC = {"hg": "gw", "hv": "v32"}; ASK = {"hg": W2, "hv": ["q0"]}
def data(arm): D = json.loads((S5.folder("cl", SRC[arm]) / "g3c_data.json").read_text()); assert D["hp"]["s5_arm"] == SRC[arm] and D["hp"].get("s5_slots", ASK[arm]) == ASK[arm] and all(len(c["target"]) == len(ASK[arm]) for c in D["calls"].values()); return D
def train(arm, seed, test):
    S5.patch(); D = data(arm); import torch
    if torch.cuda.get_device_properties(0).total_memory < 60e9: M.LONG, M.CAP = 2300, 5000
    torch.manual_seed(G.SEED_DATA + 10 * seed); S5.use(ASK[arm]); L = B.LM(); dev = L.m.device; c_ = {}
    def x(k):
        if k not in c_: c = D["calls"][k]; c_[k] = Q.split([L.ids(p) for p in L.R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])]); assert len(c_[k][1]) == len(ASK[arm])
        return c_[k]
    d = S5.folder("cl", arm); d.mkdir(parents=True, exist_ok=True); tr, va = list(D["train"][str(seed)]), list(D["val"]); tag = f"g3c_geo_s{seed}"
    if test: size = lambda k: len(x(k)[0]) + sum(map(len, x(k)[1])); tr, va, tag = sorted(tr, key=size)[-4:] + tr[:4], va[:4], tag + "_test"  # noqa: E731
    print("HV TRAIN", arm, seed, len(tr), len(va), flush=True); B.run_epochs(L, tr, va, lambda k: M.angle_loss(torch, L.m, x(k), D["calls"][k]["target"], L.yid, L.nid, dev), 1e-4, 2, tag, d, seed); print("HV PEAK GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
def score(dry):
    """development rows, three seeds, metric of the final test, each student at its best read-out; interval = stricter of percentile and basic bootstrap"""
    import geo_fin as F
    F.OWN.update(hg=W2, hv=["q0"]); g, v = ("gw", "v32") if dry else ("hg", "hv"); arms = list(dict.fromkeys([g, v, "gw", "v32"])); A, st, n, ok = F.prepare({"teachers": {"cl": arms}, "seeds": [0, 1, 2], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); P, BS, R = {}, {}, {"score": {}, "each seed": {}, "minus": {}}
    for a in arms:
        z = {r: F.fits(A, st, "cl", a, [0, 1, 2], q, n) for r, q in F.ros(a).items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], BS[a] = s[b], F.mean(st, z[b], *D)
        R["score"][a] = {"read-out": b, **{str(k): round(float(q[0]), 4) for k, q in s[b].items()}}; R["each seed"][a] = [round(float(st.ev(f, *one)["total"][0]), 4) for f in z[b]]; print("HV", a, R["score"][a], R["each seed"][a], flush=True)
    for x, y in dict.fromkeys([(g, v), ("gw", "v32"), (g, "gw"), (v, "v32")]):
        if x == y: continue
        R["minus"][f"{x} - {y}"] = q = {}
        for k in ("total", "FE", "TSB"): d = float(P[x][k][0] - P[y][k][0]); lo, hi = np.percentile(BS[x][k] - BS[y][k], [2.5, 97.5]); q[k] = [round(d, 4), round(float(min(lo, 2 * d - hi)), 4), round(float(max(hi, 2 * d - lo)), 4)]
        print("HV", x, "-", y, q, flush=True)
    R["PASS"] = R["minus"][f"{g} - {v}"]["total"][1] > 0; print("HV RESULT", "(dry run, no decision)" if dry else "PASS" if R["PASS"] else "NOT PASSED", flush=True)
    if not dry: o = Path("/home/arya/geodistill/results/geo_hv_dev.json"); assert not o.exists(); o.write_text(json.dumps(R, indent=1))
def selftest():
    a, b = data("hg"), data("hv"); assert a["train"] == b["train"] and a["val"] == b["val"] and all(len(set(a["train"][s])) == len(a["train"][s]) for s in "012"); S5.patch(); S5.use(W2); import transformers as tr  # noqa: F401,E401
    R = G.Render(G.variant()); k = a["train"]["0"][0]; c = a["calls"][k]; p = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"]); assert len(p) == 10; S5.use(["q0"]); q = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"]); assert q == p[:1]
    print("HV SELFTEST ok", len(a["train"]["0"]), len(a["val"]), "mean targets", np.mean([x["target"] for x in a["calls"].values()], 0).round(2), "|", round(float(np.mean([x["target"][0] for x in b["calls"].values()])), 2), S5.folder("cl", "hg").name, S5.folder("cl", "hv").name)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "selftest": selftest()
    elif s_ == "train": assert kw["arm"] in ASK; train(kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif s_ == "read": assert kw["arm"] in ASK; S5.stage_read("cl", kw["arm"], int(kw["seed"]), S5.SUITES)
    elif s_ in ("score", "dry"): score(s_ == "dry")
    else: raise SystemExit("unknown stage")
