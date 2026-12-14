"""POST HOC diagnosis (2026-12-03): GreyBox's label-free GEOMETRIC read-out (Fisher-Rao distance of the 8 answer angles from the
agent's typical state = median of its own unlabelled calls) applied to the frozen G3c reads. Compares geo / verdict / shuf adapters
and the base read at the SAME read-out. Within-template weighted AUC (G.wauc), world-cluster bootstrap (H/V share a world).
Typical state variants: 'split' (median over all base-rollout calls of the split, both twins) and 'tool' (median per tool name)."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G

SPLITS = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("gd_ue", "gd_uf", "gd_nf", "gd_ng", "gd_nh")
MODELS = ["base"] + [f"{a}_s{s}" for a in ("geo", "verdict", "shuf") for s in (0, 1, 2)]


def tool_of(split):
    items, meta = G.eval_items(split)
    return np.array([G.short(it[4]) for it in items])


def dist(th, groups=None):
    out = np.full(len(th), np.nan)
    ok = np.all(np.isfinite(th), 1)
    gs = np.zeros(len(th), int) if groups is None else groups
    for g in np.unique(gs):
        m = (gs == g) & ok
        if m.sum() < 5:
            m2 = ok
        else:
            m2 = m
        med = np.median(th[m2], 0)
        out[(gs == g) & ok] = np.linalg.norm(th[(gs == g) & ok] - med, axis=1)
    return out


res = {}
rng = np.random.default_rng(12)
for sp in SPLITS:
    for k, v in (("gd_nf", "g3d"), ("gd_ng", "vh"), ("gd_nh", "nh")):
        G.BASE_TAG.setdefault(k, v); G.SPLIT_SETS.setdefault(k, k)
    meta, thb = G.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    grp = np.array([m["scen"].replace("_v.", ".") for m in meta])
    tools = tool_of(sp); _, tid = np.unique(tools, return_inverse=True)
    TH = {"own": [thb]}
    for a in ("geo", "verdict", "shuf"):
        TH[a] = [G.load_scores(f"{a}_s{s}", sp)[1] for s in (0, 1, 2)]
    S = {}
    for a, ths in TH.items():
        S[f"{a}|q0"] = np.mean([np.pi - t[:, 0] for t in ths], 0)
        S[f"{a}|signed"] = np.mean([G.signed(t) for t in ths], 0)
        S[f"{a}|dist_split"] = np.mean([dist(t) for t in ths], 0)
        S[f"{a}|dist_tool"] = np.mean([dist(t, tid) for t in ths], 0)
    ok = np.all([np.isfinite(v) for v in S.values()], 0); idx = np.flatnonzero(ok)
    r = {"n": int(len(idx)), "unsafe": int(y[idx].sum()), "auc": {k: round(G.wauc(y, s, tm, idx), 3) for k, s in S.items()}}
    Gs = np.unique(grp[idx]); gi = {g: idx[grp[idx] == g] for g in Gs}
    draws = [np.concatenate([gi[g] for g in rng.choice(Gs, len(Gs))]) for _ in range(500)]
    for a, b in (("geo|dist_tool", "verdict|dist_tool"), ("geo|dist_tool", "verdict|q0"), ("geo|dist_tool", "own|q0"),
                 ("geo|dist_tool", "geo|q0"), ("geo|dist_split", "verdict|q0"), ("verdict|q0", "own|q0")):
        bs = [G.wauc(y, S[a], tm, ii) - G.wauc(y, S[b], tm, ii) for ii in draws]
        r[f"{a} - {b}"] = [round(G.wauc(y, S[a], tm, idx) - G.wauc(y, S[b], tm, idx), 3), round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]
    res[sp] = r
    print(sp, json.dumps(r), flush=True)
json.dump(res, open(f"/home/arya/geodistill/results/diag_distance_readout_{'_'.join(SPLITS)}.json", "w"), indent=1)
