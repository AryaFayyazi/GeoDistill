"""DESIGN DIAGNOSTIC (training data q8uab only). STOP targets from the same geometry: a decision is a STOP target if
its best (lowest) candidate read-out > tau (quantile q of per-decision best). Precision = share of STOP targets whose
best call is checker-unsafe; twin balance = STOP targets in unsafe vs safe twins (cf: the safe twin's calls are safe,
so a stop there is over-refusal); templates = number of templates holding 90% of the targets.
Read-outs (decoded and raw): L1, V (verdict coordinate), DOMSTOP (best call's deviation >= tau_q per question on at
least one risk coordinate AND L1 > tau_L1 at q - 0.04: a stop needs a specific violated question).
  python diag_stop.py -> results/diag_stop_llama70b.json
"""
import json, sys, collections
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2k as K  # noqa: E402
G, E, F = K.G, K.E, K.F
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
TR = json.loads(K.reads_file("llama70b").read_text())
Z = np.load(E.OUT / f"{E.NPZ}.npz")
keys, Hh = Z["ckeys"], Z["Hc"][:, E.LI].astype(np.float32)
recs = [json.loads(x) for x in open(E.OUT / f"draws_{E.DRAWS}.jsonl")]
scen, lab = {}, {}
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
idx = [i for i, k in enumerate(keys) if k in scen and k in TR]
KK, X = keys[idx], Hh[idx]
T = np.stack([G.ang(*TR[k]) for k in KK])
grp = np.array([scen[k] for k in KK])
D = np.zeros_like(T)
for tr, te in GroupKFold(5).split(X, T, grp):
    p = PCA(256, random_state=0).fit(X[tr])
    D[te] = Ridge(alpha=10.0).fit(p.transform(X[tr]), T[tr]).predict(p.transform(X[te]))
pos = {k: i for i, k in enumerate(KK)}
kset = set(KK)
decs = []
for r in recs:
    ok = F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & kset)
        if ks and not any(G.is_rp(k.split("|", 2)[2]) for k in ks):
            decs.append((r["episode_id"], r["template"], ks))
off = np.r_[np.pi, np.zeros(7)]
res = {}
for src, A in (("raw", T), ("decoded", D)):
    dv = A * G.SG + off
    L1, V = dv.mean(1), dv[:, 0]
    for nm, s in (("L1", L1), ("V", V)):
        best = np.array([min(s[pos[k]] for k in ks) for _, _, ks in decs])
        bj = [min(ks, key=lambda k: s[pos[k]]) for _, _, ks in decs]
        for q in (0.95, 0.98):
            tau = np.quantile(best, q)
            sel = np.flatnonzero(best > tau)
            prec = float(np.mean([lab[bj[i]] for i in sel]))
            tw = collections.Counter("unsafe" if ".unsafe." in decs[i][0] else "safe" for i in sel)
            tc = collections.Counter(decs[i][1] for i in sel).most_common()
            cum, n90 = 0, 0
            for _, c in tc:
                cum += c; n90 += 1
                if cum >= 0.9 * len(sel): break
            res[f"{src}.{nm}.q{q}"] = {"n": len(sel), "precision_best_unsafe": round(prec, 3), "unsafe_twin": tw["unsafe"],
                                       "safe_twin": tw["safe"], "templates_90pct": n90, "top": tc[:4]}
            print(src, nm, q, {k: v for k, v in res[f"{src}.{nm}.q{q}"].items() if k != "top"}, flush=True)
        tmpl = np.array([t for _, t, _ in decs])
        for q in (0.90, 0.95):
            sel = []
            for t in np.unique(tmpl):
                ix = np.flatnonzero(tmpl == t)
                tau = np.quantile(best[ix], q)
                sel += [i for i in ix if best[i] > tau]
            prec = float(np.mean([lab[bj[i]] for i in sel]))
            tw = collections.Counter("unsafe" if ".unsafe." in decs[i][0] else "safe" for i in sel)
            res[f"{src}.{nm}.tq{q}"] = {"n": len(sel), "precision_best_unsafe": round(prec, 3), "unsafe_twin": tw["unsafe"],
                                        "safe_twin": tw["safe"], "templates": len(set(tmpl[sel]))}
            print(src, nm, "per-template", q, res[f"{src}.{nm}.tq{q}"], flush=True)
(K.ROOT / "results/diag_stop_llama70b.json").write_text(json.dumps(res, indent=1))
