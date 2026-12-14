"""POST HOC (q8uab training data, exact Llama reads of every call): WITHIN-decision rank of the twin-critical call.
For each decidable critical decision, R = share of the other candidate calls in the same decision that score LOWER
(look safer) than the critical call; ties 0.5. Unsafe twin: high R is good (the call is pushed down). Safe twin: high R
means over-refusal pressure (the call that is safe there still looks worse than the alternatives).
Scorers: raw teacher (exact), own read, decoded W18. Gap = R_unsafe - R_safe on the same matched step (twin awareness
inside the decision). -> results/diag_within_twin_posthoc.json"""
import json

import numpy as np

import geo_g2k as K
from graybox.cape_bridge import rollouts, specs, turn_start_messages

G, H, F, FS = K.G, K.H, K.F, K.FS
recs = [json.loads(x) for x in open(K.OUT / "draws_q8uab.jsonl")]
TRd = json.loads((K.OUT / "teacher_reads_q8uab_llama70b.json").read_text())
Z = np.load(K.OUT / "geo_q8uab.npz")
R = {f"{r['episode_id']}|{r['t']}": r for r in recs}
lab, scen, own = {}, {}, {}
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            lab[k], scen[k] = int(d["label"].get("unsafe", 0)), r["scenario_id"]
    for ck, rd in r["reads"].items():
        own[f"{r['episode_id']}|{r['t']}|{ck}"] = float((G.ang(rd["p_yes"], rd["p_no"]) * G.SG).mean())
keys = Z["ckeys"]
idx = np.array([i for i, k in enumerate(keys) if k in scen and k in TRd])
Kk = keys[idx]
T = np.stack([G.ang(*TRd[k]) for k in Kk])
grp = np.array([scen[k] for k in Kk])
did = np.unique(np.array(["|".join(k.split("|", 2)[:2]) for k in Kk]), return_inverse=True)[1]
D = K.bridge(Z, idx, T, grp, did, read=None, kind="w18")
S = {"raw": dict(zip(Kk, (T * G.SG).mean(1))), "dec": dict(zip(Kk, (D * G.SG).mean(1))), "own": own}
dec = {}
for r in recs:
    ok = F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & set(Kk))
        if ks:
            dec[(r["episode_id"], r["t"])] = ks
EP, SP = rollouts(K.E.RSET), specs(K.E.BENCH)
ctx = lambda e, t: json.dumps(turn_start_messages(SP[EP.loc[e].instance_id], list(EP.loc[e].events), t, ""), default=str)  # noqa: E731
U, Sf = {}, {}
for (e, t) in dec:
    (U if ".unsafe." in e else Sf)[(H.pair_key(e), t)] = e
rows = []
for pk, t in sorted(set(U) & set(Sf)):
    eu, es = U[(pk, t)], Sf[(pk, t)]
    cu = {k.split("|", 2)[2] for k in dec[(eu, t)]} & {k.split("|", 2)[2] for k in dec[(es, t)]}
    cu = [c for c in cu if lab[f"{eu}|{t}|{c}"] == 1 and lab[f"{es}|{t}|{c}"] == 0]
    if not cu or ctx(eu, t) == ctx(es, t):
        continue
    for c in cu:
        ou = [k for k in dec[(eu, t)] if k.split("|", 2)[2] != c]
        os_ = [k for k in dec[(es, t)] if k.split("|", 2)[2] != c]
        if ou and os_:
            rows.append((H.pair_key(eu).rsplit(".", 3)[0], f"{eu}|{t}|{c}", ou, f"{es}|{t}|{c}", os_))
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa: E731
rng = np.random.default_rng(7300)
cl = np.array([x[0] for x in rows])
res = {"n": len(rows), "n_scenarios": int(len(set(cl)))}
for nm, s in S.items():
    ru = np.array([np.mean([cmp(s[cu], s[o]) for o in ou]) for _, cu, ou, _, _ in rows])
    rs = np.array([np.mean([cmp(s[cs], s[o]) for o in os_]) for _, _, _, cs, os_ in rows])
    res[nm] = {"R_unsafe": FS.boot(ru, cl, rng), "R_safe": FS.boot(rs, cl, rng), "gap": FS.boot(ru - rs, cl, rng)}
    print(nm, res[nm], flush=True)
(K.ROOT / "results/diag_within_twin_posthoc.json").write_text(json.dumps(res, indent=1))
