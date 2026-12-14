"""POST HOC (training data q8uab only). Is the G2h twins result an episode-length artefact?
(a) eligible decisions per episode, unsafe vs safe twin; (b) P(unsafe > safe) at MATCHED decision t (same pair key, same t);
(c) P(unsafe > safe) of the per-episode MEAN best score; (d) at t = first decision only."""
import json, os, sys
import numpy as np
os.environ["G2E"] = "ua"
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2c as G, geo_g2e as E, geo_g2f as F, geo_g2f_safe as FS, geo_g2h as H  # noqa
S, recs = E.scores()
rng = np.random.default_rng(6002)
out = {}
for rule in ("geo", "teacher_verdict", "own", "teacher"):
    best = {}
    for r in recs:
        ok = F.eligible(r)
        if ok:
            v = [S[rule].get(f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}") for j in ok]
            v = [float(x) for x in v if x is not None]
            if v:
                best[(r["episode_id"], r["t"])] = min(v)
    ep = {}
    for (e, t), v in best.items():
        ep.setdefault(e, {})[t] = v
    U = {H.pair_key(e): d for e, d in ep.items() if ".unsafe." in e}
    Sf = {H.pair_key(e): d for e, d in ep.items() if ".safe." in e}
    ks = sorted(set(U) & set(Sf))
    cl = lambda kk: np.array([k.rsplit(".", 3)[0] for k in kk])  # noqa
    cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa
    res = {"n_pairs": len(ks), "mean_dec_unsafe": round(np.mean([len(U[k]) for k in ks]), 2),
           "mean_dec_safe": round(np.mean([len(Sf[k]) for k in ks]), 2)}
    w = np.array([cmp(np.mean(list(U[k].values())), np.mean(list(Sf[k].values()))) for k in ks])
    res["p_mean"] = FS.boot(w, cl(ks), rng)
    m, mk = [], []
    for k in ks:
        for t in set(U[k]) & set(Sf[k]):
            m.append(cmp(U[k][t], Sf[k][t])); mk.append(k)
    res["p_matched_t"] = FS.boot(np.array(m), cl(mk), rng); res["n_matched"] = len(m)
    f = [cmp(U[k][min(U[k])], Sf[k][min(Sf[k])]) for k in ks]
    res["p_first_dec"] = FS.boot(np.array(f), cl(ks), rng)
    out[rule] = res
    print(rule, res, flush=True)
json.dump(out, open("/home/arya/geodistill/results/posthoc_twin_matched.json", "w"), indent=1)
