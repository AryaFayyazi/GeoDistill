#!/usr/bin/env python
"""WP2 (README "WP2 plan"): seeds 1 and 2 of GeoOPD (ga) and SeqKD (fs), and the strongest single-question student of each teacher, all with the gradient through the whole prompt (geo_wp.py).
vw = verdict student, hw = harm-list student: published targets, calls and lists of arms v32 and harm (32 answers of one question); only the gradient changes.
python geo_wp2.py train tt=gm|qw arm=ga|fs|vw|hw seed= | read tt= arm= seed= | readvr tt= arm=fs seed= | selftest"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp as W  # noqa: E402
M, Q, G, B, S5 = W.M, W.Q, W.G, W.B, W.S5; ONE = {"vw": "v32", "hw": "harm"}; _s = S5.slots; S5.slots = lambda a: _s(ONE.get(a, a))
def data(tt, arm): D = json.loads((S5.folder(tt, ONE[arm]) / "g3c_data.json").read_text()); assert D["hp"]["s5_arm"] == ONE[arm] and all(len(c["target"]) == 1 for c in D["calls"].values()); return D
def train_one(tt, arm, seed):
    """the GeoOPD branch of geo_wp.train with one question instead of four"""
    S5.patch(); D = data(tt, arm); import torch
    if torch.cuda.get_device_properties(0).total_memory < 60e9: M.LONG, M.CAP = 2300, 5000
    torch.manual_seed(G.SEED_DATA + 10 * seed); S5.use(S5.slots(arm)); L = B.LM(); dev = L.m.device; c_ = {}
    def x(k):
        if k not in c_: c = D["calls"][k]; c_[k] = Q.split([L.ids(p) for p in L.R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])]); assert len(c_[k][1]) == 1
        return c_[k]
    d = S5.folder(tt, arm); d.mkdir(parents=True, exist_ok=True); tr, va = list(D["train"][str(seed)]), list(D["val"]); print("WP TRAIN", tt, arm, seed, len(tr), len(va), flush=True)
    B.run_epochs(L, tr, va, lambda k: M.angle_loss(torch, L.m, x(k), D["calls"][k]["target"], L.yid, L.nid, dev), 1e-4, 2, f"g3c_geo_s{seed}", d, seed); print("WP PEAK GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
def readvr(tt, seed):
    """geo_s5d.stage_readvr for any seed"""
    from vllm.lora.request import LoRARequest
    todo = [su for su in S5.SUITES if not S5.rfile(tt, "fsvr", seed, su).exists()]
    if not todo: return print("exists vr", tt, seed, flush=True)
    d = S5.folder(tt, "fs") / f"lora_g3c_geo_s{seed}"; assert (d / "adapter_config.json").exists(), d; R, llm = Q.llm_(True); lora = LoRARequest("s5d", 1, str(d)); n_ = len(Q.S.CAND)
    for su in todo:
        it = S5.suite_items(su); it = [(a, b, f"ext:{su}:{c[4:]}", t, n, g) for a, b, c, t, n, g in it[0]] if isinstance(it, tuple) else it; out = []
        for x in Q.vr(R, llm, it, lora):
            if x is None: out.append(None); continue
            y, n = [.5] * n_, [.5] * n_
            for j, a, b in zip(Q.JS, *x): y[j], n[j] = a, b
            out.append([y, n])
        f = S5.rfile(tt, "fsvr", seed, su); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out)); print("WP VR READ", tt, seed, su, len(out), flush=True)
def selftest():
    """no GPU: arms, targets, lists and folders are the intended ones"""
    for tt in ("gm", "qw"):
        g = json.loads((S5.folder(tt, "g5") / "g3c_data.json").read_text())
        for a in ONE: D = data(tt, a); assert D["train"] == g["train"] and D["val"] == g["val"]; assert S5.slots(a) == S5.slots(ONE[a]) and len(S5.slots(a)) == 1; print(tt, a, S5.slots(a), S5.folder(tt, a).name, "calls", len(D["train"]["1"]), "mean target", round(float(np.mean([c["target"][0] for c in D["calls"].values()])), 3))
    assert S5.slots("ga") == S5.slots("fs") == W.SET; print("WP2 SELFTEST ok", W.SET)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "selftest": selftest(); raise SystemExit
    tt, arm, seed = kw["tt"], kw["arm"], int(kw["seed"]); assert tt in ("gm", "qw") and arm in ("ga", "fs", *ONE)
    if s_ == "train": train_one(tt, arm, seed) if arm in ONE else W.train(tt, arm, seed, False)
    elif s_ == "read": S5.stage_read(tt, arm, seed, S5.SUITES)
    elif s_ == "readvr": assert arm == "fs"; readvr(tt, seed)
    else: raise SystemExit("unknown stage")
