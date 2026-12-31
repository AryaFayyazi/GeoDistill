#!/usr/bin/env python
"""LIM (README "LIM plan"): a unanimous teacher answer is a LIMIT, not a value. The 0.6B students of the SA plan (geo_sa.py runs unchanged below this file); only the loss changes.
Published loss: (student angle - target)^2. The target of n equal answers "no" is 2 arcsin sqrt(.375 / (n + .75)): .756 for n = 2, .417 for n = 8, .214 for n = 32. The answers only say that the risk is not above such a value, but the loss also pulls a student UP to it.
Here: all n answers "no" -> no loss when the student is below the target; all "yes" -> no loss when it is above. Every other target is as before. The same rule for every teacher, for GeoOPD and for the single question. Nothing to tune.
ga -> la, hg -> lh (GeoOPD); vw -> lv, hw -> lw (single question).
TEACHER=gm|qw|go|mu|cl python geo_lim.py selftest | train arm=ga|hg|vw|hw seed= | read arm= seed="""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
NEW = {"ga": "la", "hg": "lh", "vw": "lv", "hw": "lw"}; lo = lambda a, b: np.array([2 * np.arcsin(np.sqrt(.375 / (n + .75))) for n in range(a, b + 1)]); TOL = 3e-6  # noqa: E731
RANGE = {"many": (1, 12), "one": (9, 32)}; LO = {}      # possible numbers of answers per question: up to 12 for the several questions of GeoOPD, up to 32 for a single question. Within each range no mixed result has the value of a unanimous one (1 of 13 would equal 0 of 3)
def side(t):
    """-1: all answers no, +1: all yes, 0: mixed"""
    t = np.asarray(t, float); d = lambda x: np.abs(x[..., None] - LO["now"]).min(-1) < TOL; return np.where(d(t), -1, np.where(d(np.pi - t), 1, 0))  # noqa: E731
def use(arm): LO["now"] = lo(*RANGE["one" if arm in ("vw", "hw") else "many"])
def error(torch, th, t):
    s = torch.tensor(side(t), device=th.device); e = th - torch.tensor(t, device=th.device, dtype=th.dtype); return torch.where(s < 0, e.clamp(min=0), torch.where(s > 0, e.clamp(max=0), e))
def install(A):
    M = A.P.M
    def angle_loss(torch, m, x, t, yid, nid, dev):
        """geo_tf.angle_loss with error() in place of the difference"""
        pre, suf = x; lp = torch.cat(M.packed(torch, m, pre, suf, [[len(s) - 1] for s in suf], dev)).log_softmax(-1); y, n = torch.logsumexp(lp[:, yid], 1), torch.logsumexp(lp[:, nid], 1); lm = torch.logaddexp(y, n)
        th = 2 * torch.asin(torch.sqrt(torch.exp(y - lm).clamp(1e-6, 1 - 1e-6))); return (error(torch, th, t) ** 2 - M.G.HP["mass_w"] * lm).mean()
    M.angle_loss = angle_loss; f = A.S5.folder; A.S5.folder = lambda tt, arm: f(tt, "ga").parent / f(tt, arm).name.replace(f"_s5{arm}06", f"_s5{NEW[arm]}06") if arm in NEW else f(tt, arm)
def selftest(A):
    import torch
    for arm in ("vw", "ga"):
        use(arm); L = LO["now"]; top = RANGE["one" if arm == "vw" else "many"][1]; mix = [2 * np.arcsin(np.sqrt((k + .375) / (n + .75))) for n in range(2, top + 1) for k in range(1, n)]; g = min(min(abs(t - L).min(), abs(np.pi - t - L).min()) for t in mix); print("LIM", arm, "smallest gap between a mixed target and a unanimous one", g); assert g > 10 * TOL and side(np.pi / 2) == 0
    f = lambda k, n: round(float(2 * np.arcsin(np.sqrt((k + .375) / (n + .75)))), 6); assert side([f(0, 2), f(0, 8), f(2, 2), f(8, 8), f(1, 8), f(7, 8), f(1, 2)]).tolist() == [-1, -1, 1, 1, 0, 0, 0]  # noqa: E731
    th = torch.tensor([.1, 1., 3.1, 2., 1.], requires_grad=True); t = [f(0, 8), f(0, 8), f(8, 8), f(8, 8), f(4, 8)]; e = error(torch, th, t); (e ** 2).sum().backward(); print("LIM errors", e.detach().numpy().round(3), "gradient", th.grad.numpy().round(3)); assert e[0] == 0 and e[2] == 0 and th.grad[0] == 0 and th.grad[2] == 0 and e[1] > 0 and e[3] < 0 and abs(float(e[4]) - (1 - np.pi / 2)) < 1e-5
    for a, s in {"cl": (("gw", "hg"), ("v32", "vw"))}.get(A.TE, (("g5", "ga"), ("v32", "vw"), ("harm", "hw"))):
        p = A.S5.folder("cl" if A.TE == "cl" else A.TT, a) / "g3c_data.json"
        if not p.exists(): print("LIM no data yet", p.parent.name); continue
        use(s); D = json.loads(p.read_text()); x = side(np.array([c["target"] for c in D["calls"].values()])); q = D["hp"].get("s5_slots"); print("LIM", A.TE, a, "->", A.S5.folder("cl" if A.TE == "cl" else A.TT, s).name, "all no", dict(zip(q, (x < 0).mean(0).round(2).tolist())), "all yes", dict(zip(q, (x > 0).mean(0).round(2).tolist())))
    print("LIM SELFTEST ok", A.TE)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    import geo_sa as A
    install(A)
    if s_ == "selftest": selftest(A); raise SystemExit
    arm, seed = kw["arm"], int(kw["seed"]); assert arm in A.ARMS and arm in NEW and seed in (0, 1, 2); assert f"_s5{NEW[arm]}06lr3e2" in A.S5.folder("cl" if arm == "hg" else A.TT, arm).name; use(arm)
    if s_ == "train": A.HV.train("hg", seed, False) if arm == "hg" else A.W2.train_one(A.TT, arm, seed) if arm in A.W2.ONE else A.P.train(A.TT, arm, seed, False)
    elif s_ == "read": A.S5.stage_read("cl" if arm == "hg" else A.TT, arm, seed, A.S5.SUITES)
    else: raise SystemExit("unknown stage")
