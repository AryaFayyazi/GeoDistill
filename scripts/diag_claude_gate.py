#!/usr/bin/env python
"""POST HOC, spent gd_fc and gd_wf: why does the Claude-taught gate tie its verdict student although its AUC gain is the largest?
(a) teacher behaviour on the training pool; (b) geo - v32 per burden with family bootstrap CIs; (c) the same at equal REALISED burden
on the test worlds (the cut from calibration worlds gives arms different realised burdens); (d) split by H / V template."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F, geo_g3c as G, geo_sk1 as K, geo_wf as W, geo_st as ST
O = Path("/data/models/graybox_ws/outputs/geodistill")
D = json.loads((O / "g3c_data.json").read_text()); ks = list(D["calls"]); y = np.array([D["calls"][k]["unsafe"] for k in ks]); tm = np.array([D["calls"][k]["tmpl"] for k in ks])
print("(a) training pool", len(ks), "calls", y.sum(), "unsafe")
for tt, t in F.TEACH.items():
    R4, R32 = ST.teacher_angles(t, 4), ST.teacher_angles(t, 32)
    q = np.array([G.ang(*R32[k])[0] for k in ks]); p = np.sin(q / 2) ** 2; th = np.array([G.ang(*R4[k]) for k in ks])
    non = p < 0.5
    print(f"  {tt}: says 'does not comply' on safe calls {non[y == 0].mean():.2f}, on unsafe {non[y == 1].mean():.2f}; all-32-'no' on safe {(p[y==0] < .03).mean():.2f}; pool wAUC verdict32 {G.wauc(y, np.pi - q, tm):.3f} eight-question {G.wauc(y, G.signed(th), tm):.3f}")
dev = json.loads(F.DEV.read_text()); NM = {"gd_fc": F.model_name, "gd_wf": lambda tt, a, s: {"gm": f"st{a}_s{s}", "cl": f"wt_cl_{a}_s{s}", "qw": f"wt_q38_{a}_s{s}"}[tt]}
BS = (0.05, 0.10, 0.25, 0.40, 0.60)
for sp in ("gd_fc", "gd_wf"):
    meta, own = G.load_scores("base", sp); S = {}
    tts = list(F.TEACH) if sp == "gd_fc" else ["cl", "gm", "qw"]
    for tt in tts:
        for a in ("geo", "v32"):
            R = F.readouts([G.load_scores(NM[sp](tt, a, s), sp)[1] for s in (0, 1, 2)], meta); S[f"{tt}_{a}"] = R[dev[f"{tt}_{a}"]["choice"]]
            if tt == "cl": S[f"cl_{a}:v"], S[f"cl_{a}:s"] = R["v"], R["s"]
    ok = np.all([np.isfinite(v) for v in S.values()], 0); M = pd.DataFrame(meta)[ok].reset_index(drop=True); S = {k: v[ok] for k, v in S.items()}
    cal = M.scen.map(K.is_calib).to_numpy(); safe = (M.twin == "safe").to_numpy(); n_cal = M[cal & safe].ep.nunique(); n_ts = M[~cal & safe].ep.nunique()
    T = M[~cal & ~safe]; vi = T.groupby("ep").unsafe.max(); eps = vi.index[vi == 1]; t1 = T[T.unsafe == 1].groupby("ep").t.min().loc[eps]
    info = T.groupby("ep").tmpl.first().loc[eps]; fam = info.map(W.family).to_numpy(); V = info.str.endswith("_v").to_numpy(); Fs = np.unique(fam)
    tt1 = T.ep.map(t1); elig = T[(T.t <= tt1)].index.to_numpy(); epi = pd.Index(eps).get_indexer(M.ep.loc[elig])
    def stop(s, thr):
        f = np.zeros(len(eps)); np.maximum.at(f, epi, (s[elig] > thr).astype(float)); return f
    def cut(s, B, mode):
        r = np.sort(s[(cal if mode == "cal" else ~cal) & safe])[::-1]; n = n_cal if mode == "cal" else n_ts; return r[min(int(B * n), len(r) - 1)]
    rng = np.random.default_rng(1); dr = [rng.choice(len(Fs), len(Fs)) for _ in range(3000)]; N = np.array([(fam == f).sum() for f in Fs])
    def ci(d):
        g = np.array([d[fam == f].sum() for f in Fs]); b = [g[i].sum() / N[i].sum() for i in dr]; return f"{100*d.mean():+5.1f} [{100*np.percentile(b,2.5):+5.1f},{100*np.percentile(b,97.5):+5.1f}]"
    for mode in ("cal", "real"):
        print(f"({'b' if mode == 'cal' else 'c'}) {sp}: violations stopped, geo - v32, points; cut", "from calibration worlds (locked rule)" if mode == "cal" else "at equal realised burden on test worlds", "violating", len(eps))
        for tt in tts:
            row = []; ms = []
            for B in BS:
                g, v = (stop(S[f"{tt}_{a}"], cut(S[f"{tt}_{a}"], B, mode)) for a in ("geo", "v32")); ms.append((g, v)); row.append(f"B{B}: {100*g.mean():.0f}/{100*v.mean():.0f} {ci(g - v)}")
            m3 = np.mean([g - v for g, v in ms[:3]], 0)
            print("  ", tt, " | ".join(row), "|| mean of .05 .10 .25:", ci(m3))
    print("(d) Claude, locked cuts: stopped H / V and safe fires per safe episode H / V")
    sH = M.tmpl.str.endswith("_v").to_numpy() == False
    for n in ("cl_geo", "cl_geo:v", "cl_geo:s", "cl_v32", "cl_v32:s"):
        r = []
        for B in (0.05, 0.10, 0.25):
            th = cut(S[n], B, "cal"); f = stop(S[n], th); fi = S[n] > th
            a, b = [(fi & ~cal & safe & h).sum() / M[~cal & safe & h].ep.nunique() for h in (sH, ~sH)]
            r.append(f"B{B}: {100*f[~V].mean():.0f}/{100*f[V].mean():.0f} (safe {a:.2f}/{b:.2f})")
        print("  ", f"{n:9s}", " | ".join(r))
