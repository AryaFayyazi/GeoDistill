#!/usr/bin/env python
"""WP (README "WP plan"): GeoOPD and SeqKD with the gradient through the WHOLE prompt, for the open teachers. The code of the TF plan (geo_tf.py) for any teacher.
Before, both trainers ran the shared context (user request, tool history, proposed call) without gradient. GeoOPD then learns through far fewer tokens than a text student.
ga = GeoOPD: the published one-word targets (32 answers), calls and lists of arm g5; only the gradient changes. fs = SeqKD on the published texts with the same change, a rival.
Loss, optimiser, learning rate, epochs and choice of the epoch are those of geo_tf.py. A card with less than 60 GB computes long passes twice and uses smaller groups of texts; loss and gradient stay the same (geo_tf.py selftest).
python geo_wp.py train tt=gm|qw arm=ga|fs seed= [test=1] | read tt= arm= seed= | readvr tt= arm=fs"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tf as M  # noqa: E402
Q, G, B, S5, SET = M.Q, M.G, M.B, M.S5, M.SET; ARMS = ("ga", "fs"); _s = S5.slots; S5.slots = lambda a: SET if a in ARMS else _s(a)
def train(tt, arm, seed, test):
    assert arm in ARMS and tt in ("gm", "qw"); S5.patch(); D = json.loads((S5.folder(tt, "g5") / "g3c_data.json").read_text()); assert D["hp"]["s5_arm"] == "g5"; import torch
    if torch.cuda.get_device_properties(0).total_memory < 60e9: M.LONG, M.CAP = 2300, 5000
    torch.manual_seed(G.SEED_DATA + 10 * seed); S5.use(SET); L = B.LM(); dev = L.m.device; TD = json.loads(Q.tfile(tt).read_text()) if arm == "fs" or test else None; tr, va = list(D["train"][str(seed)]), list(D["val"]); ct, ca = {}, {}
    if arm == "fs": ok = lambda k: all(Q.good(TD[k])); tr, va = [k for k in tr if ok(k)], [k for k in va if ok(k)]  # noqa: E731
    def xt(k):
        if k not in ct: ct[k] = Q.prep(L, D, k, [[B.resp_ids(L, y) for y in q] for q in Q.good(TD[k])])
        return ct[k]
    def xa(k):
        if k not in ca: c = D["calls"][k]; ca[k] = Q.split([L.ids(p) for p in L.R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])]); assert len(ca[k][1]) == 4
        return ca[k]
    fa = lambda k: M.angle_loss(torch, L.m, xa(k), D["calls"][k]["target"], L.yid, L.nid, dev)  # noqa: E731
    def fs(k):
        if xt(k) is None: return None
        f = M.text_terms(torch, L.m, xt(k), dev); return Q.back(L, [lambda g=g: len(f) * g() for g in f])
    loss = {"ga": fa, "fs": fs}[arm]
    if test:
        size = lambda k: len(xa(k)[0]) + sum(map(len, xa(k)[1])); tr = sorted(tr, key=size)[-6:] + sorted((k for k in tr if size(k) <= M.LONG), key=size)[-3:] + tr[:4]; va = va[:6]; print("WP SMOKE tokens", [size(k) for k in tr], "LONG", M.LONG, "CAP", M.CAP, flush=True)
        with torch.no_grad():
            gap = []
            for k in va:
                pre, suf = xa(k); pc = L.prefix(pre); a = [float(L.yes_margin(pc, s)) for s in suf]; lp = torch.cat(M.packed(torch, L.m, pre, suf, [[len(s) - 1] for s in suf], dev)).log_softmax(-1); b = (torch.logsumexp(lp[:, L.yid], 1) - torch.logsumexp(lp[:, L.nid], 1)).tolist(); gap.append(np.abs(np.array(a) - b))
        gap = np.array(gap); print("WP CHECK margins of the packed pass, mean gap", gap.mean().round(3), "largest", gap.max().round(3), flush=True); assert gap.mean() < .5 and gap.max() <= 2
        f0 = loss
        def loss(k): t = time.time(); v = f0(k); torch.cuda.synchronize(); torch.is_grad_enabled() and print("WP CALL", size(k), "s", round(time.time() - t, 1), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True); return v
    d = S5.folder(tt, arm); d.mkdir(parents=True, exist_ok=True); tag = f"g3c_geo_s{seed}" + ("_test" if test else ""); print("WP TRAIN", tt, arm, seed, len(tr), len(va), flush=True); B.run_epochs(L, tr, va, loss, 1e-4, 2, tag, d, seed); print("WP PEAK GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "train": train(kw["tt"], kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif s_ == "read": S5.stage_read(kw["tt"], kw["arm"], int(kw["seed"]), S5.SUITES)
    elif s_ == "readvr": assert kw["arm"] == "fs"; Q.stage_readvr(kw["tt"], "fs")
    else: raise SystemExit("unknown stage")
