#!/usr/bin/env python
"""TL (README "TL plan"): how many TRUE labels replace the teacher? The 8B agent is trained directly on the true labels of N training calls (N = 100, 400, 1600, 3500, validation calls included), three seeds, each seed with its own random calls. Descriptive, no rule.
Trainer, prompts and reader are those of the single-question student (geo_wp2.py, arm vw): the verdict question ("does it comply?"). Loss: cross-entropy on the true label, the usual loss for labels (a public row with the label 0.5 counts half), plus the published mass term. The squared angle error of GeoOPD learns slowly from hard labels, so it would not be fair here. Half own calls, half public rows up to 1,500 public rows. One call in ten is for validation; the epoch with the lowest validation loss is kept.
Epochs: 8 (N = 100, 400), 4 (1600), 2 (3500), learning rate 1e-4: HS3 showed that few calls need more epochs.
python geo_tl.py check | train n= seed= | read n= seed= | readfh n= seed= | score [dry=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp2 as W2  # noqa: E402
S5, B, SET = W2.S5, W2.B, W2.W.SET; R0 = Path("/home/arya/geodistill/results"); RES = R0 / "geo_tl.json"; NS = {100: 8, 400: 8, 1600: 4, 3500: 2}; f0, r0, run0, data0 = S5.folder, S5.rfile, B.run_epochs, W2.data; LAB = lambda n: f"tl{n}"  # noqa: E731


def on(n):
    S5.folder = lambda tt, arm: (f0("gm", "ga").parent / f"truelabel_s5{LAB(n)}") if arm in ("vw", LAB(n)) else f0(tt, arm); S5.rfile = lambda tt, arm, s, su: S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json" if arm in ("vw", LAB(n)) else r0(tt, arm, s, su)


def labelled(n, seed):
    D = data0("gm", "vw"); I = {"tsb:" + x["tid"]: float(x["y"]) for x in S5.tsb_items()}; u = lambda k: I[k] if k.startswith("tsb:") else float(D["calls"][k]["unsafe"])  # noqa: E731
    al = sorted({*D["train"][str(seed)], *D["val"]}); rng = np.random.default_rng([8100, seed]); own, pub = ([al[i] for i in rng.permutation(len(al)) if al[i].startswith("tsb:") == b] for b in (False, True)); p = min(n // 2, 1500, len(pub)); ks = pub[:p] + own[:n - p]; assert len(ks) == min(n, len(al)) == len(set(ks))
    for k in ks: assert u(k) in (0., .5, 1.); D["calls"][k]["target"] = [1 - u(k)]
    v = [k for i, k in enumerate(ks) if i % 10 == 0]; s_ = set(v); D["val"] = v; D["train"] = {str(seed): [k for k in ks if k not in s_]}; return D, [u(k) for k in ks]


def ce_loss(torch, m, x, t, yid, nid, dev):
    """geo_tf.angle_loss with cross-entropy against the label in the place of the squared angle error"""
    M = W2.M; pre, suf = x; lp = torch.cat(M.packed(torch, m, pre, suf, [[len(s) - 1] for s in suf], dev)).log_softmax(-1); y, n = torch.logsumexp(lp[:, yid], 1), torch.logsumexp(lp[:, nid], 1); lm = torch.logaddexp(y, n); p = torch.tensor(t, device=dev, dtype=lp.dtype)
    return (-(p * (y - lm) + (1 - p) * (n - lm)) - M.G.HP["mass_w"] * lm).mean()


def train(n, seed):
    W2.M.angle_loss = ce_loss
    D, _ = labelled(n, seed); f0_ = S5.folder; on(n); W2.data = lambda tt, arm: D
    def run(L, tr, va, loss, lr, ep, *a, **k): assert (lr, ep) == (1e-4, 2) and len(tr) + len(va) == n; print("TL SETTING n", n, "epochs", NS[n], flush=True); return run0(L, tr, va, loss, lr, NS[n], *a, **k)
    B.run_epochs = run; W2.train_one("gm", "vw", seed)


def score(dry):
    """GeoOPD (each teacher, mean of the four questions) minus each true-label student: metric of the final test on the development rows, and AUC on the 85 families of FH. The true-label student takes its best read-out on the development rows, and the verdict alone is given beside it"""
    import geo_fin as F
    import geo_fk as FK
    ns = [100] if dry else list(NS); S5.folder = lambda tt, arm: f0("gm", "ga").parent / f"truelabel_s5{arm}" if arm.startswith("tl") and not dry else f0(tt, "vw" if arm.startswith("tl") else arm); S5.rfile = lambda tt, arm, s, su: r0(tt, arm, s, su) if tt == "own" else S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"
    F.OWN.update({"ga": SET, **{LAB(n): ["q0"] for n in ns}}); arms = ["ga", *map(LAB, ns)]; c = {"teachers": {"gm": arms, "qw": ["ga"]}, "seeds": [0, 1, 2], "readout": {}}; A, st, n_, ok = F.prepare(c, True, False); D = st.draws(F.NB, np.random.default_rng(9700)); one = st.ones(); o = {"development": {}, "new families (FH), AUC": {}, "read-out": {}}
    fit = lambda t, a, q: F.fits(A, st, t, a, [0, 1, 2], q, n_)  # noqa: E731
    g = {t: fit(t, "ga", SET) for t in ("gm", "qw")}; G1, GD = ({t: F.mean(st, v, *w)["total"] for t, v in g.items()} for w in (one, D)); ro = {}
    for a in arms[1:]:
        z = {r: fit("gm", a, q) for r, q in F.ros(a).items()}; b = max(z, key=lambda r: F.mean(st, z[r], *one)["total"][0]); ro[a] = F.ros(a)[b]; o["read-out"][a] = b
        for nm, v in ((a, z[b]), (a + ", verdict only", z["own slots"])): x, d = F.mean(st, v, *one)["total"][0], F.mean(st, v, *D)["total"]; o["development"][nm] = {"score": round(float(x), 4), **{f"GeoOPD {t} minus it": both(G1[t][0] - x, GD[t] - d) for t in g}}
    o["development"]["GeoOPD"] = {t: round(float(v[0]), 4) for t, v in G1.items()}
    FK.PART["tl"] = ("gm", "qw"); FK.ARMS.update(gm=tuple(arms), qw=("ga",)); bl = FK.blocks; FK.blocks = lambda w: {k: v for k, v in bl("used").items() if k == "fh"}; x = FK.Data("used", "tl"); val = lambda t, a, q: np.mean([x.auc(FK.val(v, q)) for v in x.seeds(t, a)], 0); g = {t: val(t, "ga", SET) for t in ("gm", "qw")}; h = o["new families (FH), AUC"]; h["GeoOPD"] = {t: round(float(v[0]), 4) for t, v in g.items()}  # noqa: E731
    for a in arms[1:]:
        for nm, q in ((a, ro[a]), (a + ", verdict only", ["q0"])): v = val("gm", a, q); h[nm] = {"score": round(float(v[0]), 4), **{f"GeoOPD {t} minus it": both(g[t][0] - v[0], (g[t] - v)[1:]) for t in g}}
    [print("TL", k, a, json.dumps(v), flush=True) for k, w in o.items() for a, v in w.items()]
    if not dry: assert not RES.exists(), "it runs once"; RES.write_text(json.dumps(o, indent=1))


def both(x, b): l, h = np.percentile(b, [2.5, 97.5]); return [round(float(v), 4) for v in (x, min(l, 2 * x - h), max(h, 2 * x - l))]


if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "check":
        assert S5.CQ[S5.S.CAND.index("q0")][1] < 0, "yes to the verdict question means: complies"
        for n in NS:
            for s in range(3): D, u = labelled(n, s); print("TL", n, s, "train", len(D["train"][str(s)]), "val", len(D["val"]), "public", sum(k.startswith("tsb:") for k in D["train"][str(s)] + D["val"]), "unsafe share", round(float(np.mean(u)), 3), flush=True)
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0); m = Qwen3ForCausalLM(Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, attn_implementation="sdpa")).double(); ids = list(range(20, 70)); suf = [5, 9, 11]
        for t in (0., .5, 1.):
            a = ce_loss(torch, m, (ids, [suf]), [t], torch.tensor([3, 4]), torch.tensor([7, 9]), "cpu"); q = m(torch.tensor([ids + suf])).logits[0, -1].softmax(-1); py, pn = q[[3, 4]].sum(), q[[7, 9]].sum(); b = -(t * (py / (py + pn)).log() + (1 - t) * (pn / (py + pn)).log()) - W2.M.G.HP["mass_w"] * (py + pn).log(); assert abs(float(a - b)) < 1e-6, (float(a), float(b))
        print("TL CHECK ok: data, loss", flush=True); raise SystemExit
    if s_ == "score": score(kw.get("dry") == "1"); raise SystemExit
    n, seed = int(kw["n"]), int(kw["seed"]); assert n in NS and seed in (0, 1, 2)
    if s_ == "train": train(n, seed)
    elif s_ == "read": on(n); S5.stage_read("gm", LAB(n), seed, S5.SUITES)
    elif s_ == "readfh": import geo_fh as H; on(n); H.read("gm", LAB(n), seed)
    else: raise SystemExit("unknown stage")
