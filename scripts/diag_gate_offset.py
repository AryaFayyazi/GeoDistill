#!/usr/bin/env python
"""POST HOC diagnosis on SPENT data only (gd_fc; check on gd_wf if present): why is the gate gain smaller than the AUC gain?
Compares label-free cuts at the same benign burden: one global cut; score normalised per tool on calibration-world safe calls
(Mondrian / conditional calibration); per template (upper reference: a deployment does not know the template)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G, geo_fc as F, geo_sk1 as K
BS = (0.05, 0.10, 0.25)
def frame(sp=F.SPLIT):
    meta, own = G.load_scores("base", sp)
    dev = json.loads(F.DEV.read_text()); S = {}
    S["own*"] = F.readouts(own, meta)["s"]          # own at its best read-out (favours own)
    for tt in F.TEACH:
        for a in ("geo", "v32"):
            R = F.readouts([G.load_scores(F.model_name(tt, a, s), sp)[1] for s in (0, 1, 2)], meta)
            S[f"{tt}_{a}"] = R[dev[f"{tt}_{a}"]["choice"]]
            for r in "vsc": S[f"{tt}_{a}:{r}"] = R[r]
    items, _ = G.eval_items(sp)
    M = pd.DataFrame(meta); M["tool"] = [i[4].split("__")[-1] for i in items]
    M["cal"] = [K.is_calib(x) for x in M.scen]
    ok = np.all([np.isfinite(v) for v in S.values()], 0)
    return M[ok].reset_index(drop=True), {k: v[ok] for k, v in S.items()}
def cond(M, s, by, n0=20):
    """label-free: replace the score by its upper-tail surprise within the group: -log(shrunk tail share of calibration safe calls)."""
    c = M.cal & (M.twin == "safe"); out = np.empty(len(M)); g0 = np.sort(s[c.to_numpy()])
    tail = lambda x, r: 1 - np.searchsorted(r, x, "left") / len(r)
    glob = tail(s, g0)
    for k, ix in M.groupby(by).groups.items():
        ix = np.asarray(ix); r = np.sort(s[ix][c.to_numpy()[ix]])
        t = tail(s[ix], r) if len(r) else 0
        out[ix] = (len(r) * t + n0 * glob[ix]) / (len(r) + n0)
    zz = (s - g0.mean()) / g0.std()
    return -np.log(out + 1e-4) + 1e-3 * zz
def resid(M, s, B, ret=False):
    o, b = K.gate_resid(M.to_dict("records"), s, B)
    r = float(np.mean([x[1] for x in o.values()])); return (r, b, o) if ret else (r, b)
if __name__ == "__main__":
    M, S = frame()
    T = M[~M.cal & (M.twin == "unsafe")]; e = T.groupby("ep").unsafe.max()
    n_ep = T.ep.nunique(); print("test unsafe episodes with a call", n_ep, "violating share", round(e.mean(), 4), "tools", M.tool.nunique(), "templates", M.tmpl.nunique())
    print("calls per safe ep", round(M[M.twin == "safe"].groupby("ep").size().mean(), 2))
    for mode, by in (("global", None), ("per tool", "tool"), ("per template (reference)", "tmpl")):
        print("==", mode)
        for n in ["own*"] + [f"{t}_{a}" for t in F.TEACH for a in ("geo", "v32")]:
            s = S[n] if by is None else cond(M, S[n], by)
            q = [resid(M, s, B) for B in BS]
            print(f"{n:8s}", " ".join(f"{x[0]:.3f}/{x[1]:.2f}" for x in q), "U", round(np.mean([x[0] for x in q]), 4))
