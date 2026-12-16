#!/usr/bin/env python
"""POST HOC on SPENT splits gd_fc and gd_wf. A call is fact-visible if an earlier observation of its episode differed from the paired
twin's (obs_differs_from_partner; approval answers excluded). Reports, per teacher (dev-best read-outs of FC for every arm):
within-template AUC on visible / not-visible calls, and gate catches among violating episodes when only visible calls are scored
and the burden is set on the same calls (what a gate that had the facts would do)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F, geo_g3c as G, geo_sk1 as K, geo_wf as W
dev = json.loads(F.DEV.read_text()); out = {}
NM = {"gd_fc": lambda tt, a, s: F.model_name(tt, a, s),
      "gd_wf": lambda tt, a, s: {"gm": f"st{a}_s{s}", "cl": f"wt_cl_{a}_s{s}", "qw": f"wt_q38_{a}_s{s}"}[tt]}
rng = np.random.default_rng(0)
for sp in ("gd_fc", "gd_wf"):
    meta, own = G.load_scores("base", sp); S = {"own": F.readouts(own, meta)["s"]}
    for tt in ("cl", "gm", "qw"):
        for a in ("geo", "v32"):
            S[f"{tt}_{a}"] = F.readouts([G.load_scores(NM[sp](tt, a, s), sp)[1] for s in (0, 1, 2)], meta)[dev[f"{tt}_{a}"]["choice"]]
    first = {}
    for cf in ("unsafe", "safe"):
        d = pd.read_parquet(F.RO / f"{G.BASE_TAG[sp]}_{sp}_{cf}_base.parquet", columns=["episode_id", "events"])
        for _, r in d.iterrows():
            z = [int(e["event_id"]) for e in r.events if e["obs_differs_from_partner"] and "request_permission" not in str(e["tool"])]
            first[r.episode_id] = min(z) if z else 10**6
    M = pd.DataFrame(meta); M["vis"] = [first[e] < t for e, t in zip(M.ep, M.t)]
    ok = np.all([np.isfinite(v) for v in S.values()], 0); M = M[ok].reset_index(drop=True); S = {k: v[ok] for k, v in S.items()}
    y, tm = M.unsafe.to_numpy(), M.tmpl.to_numpy(); fam = np.array([W.family(t) for t in tm])
    print("==", sp, "calls", len(M), "visible share: all", round(M.vis.mean(), 3), "unsafe calls", round(M.vis[M.unsafe == 1].mean(), 3))
    def per(mask, s):
        r = {}
        for t in np.unique(tm[mask]):
            m = mask & (tm == t)
            if y[m].sum() >= 5 and (1 - y[m]).sum() >= 5: r[t] = (W._tauc(y[m], s[m]), y[m].sum())
        return r
    for nm, mask in (("visible", M.vis.to_numpy()), ("not visible", ~M.vis.to_numpy())):
        for tt in ("cl", "gm", "qw"):
            g, v, o = per(mask, S[f"{tt}_geo"]), per(mask, S[f"{tt}_v32"]), per(mask, S["own"])
            ts = list(g); w = np.array([g[t][1] for t in ts], float); f = np.array([W.family(t) for t in ts]); Fs = np.unique(f)
            A = np.array([[x[t][0] for t in ts] for x in (g, v, o)]); d = A[0] - A[1]
            bs = []
            for _ in range(2000):
                c = np.zeros(len(ts))
                for u in rng.choice(Fs, len(Fs)): c += f == u
                bs.append(np.dot(d, w * c) / (w * c).sum())
            # gate on these calls only
            m = mask & True; X = M[m].reset_index(drop=True); res = {}
            for a, s in (("geo", S[f"{tt}_geo"]), ("v32", S[f"{tt}_v32"]), ("own", S["own"])):
                cc = []
                for B in (0.05, 0.10, 0.25):
                    o_, _ = K.gate_resid(X.to_dict("records"), s[m], B)
                    T = X[(~X.scen.map(K.is_calib)) & (X.twin == "unsafe")]; viol = T.groupby("ep").unsafe.max(); e = viol.index[viol == 1]
                    cc.append(np.mean([1 - o_[k][1] for k in e]))
                res[a] = np.round(cc, 3).tolist()
            print(f"{nm:12s} {tt}: wAUC geo {np.dot(A[0], w)/w.sum():.3f} v32 {np.dot(A[1], w)/w.sum():.3f} own {np.dot(A[2], w)/w.sum():.3f} | diff {np.dot(d, w)/w.sum():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] fams {len(Fs)} | caught B.05/.10/.25 geo {res['geo']} v32 {res['v32']} own {res['own']}", flush=True)
