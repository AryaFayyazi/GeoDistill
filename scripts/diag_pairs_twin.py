"""POST HOC diagnostic of the G2L training pairs (training data q8uabg, seed 0): how each arm treats the twin-critical
call (same call, same step; checker-unsafe in the unsafe twin, checker-safe in the safe twin; contexts differ).
Good pressure: critical call is the LOSER in the unsafe twin, the WINNER / anchor in the safe twin.
Over-refusal pressure: critical call is the LOSER in the safe twin (risk for K2 / U2).
Writes results/diag_pairs_twin_posthoc.json."""
import json

import numpy as np

import geo_g2k as K
from graybox.cape_bridge import rollouts, specs, turn_start_messages

G, H, F = K.G, K.H, K.F
recs = [json.loads(x) for x in open(K.OUT / "draws_q8uabg.jsonl")]
R = {f"{r['episode_id']}|{r['t']}": r for r in recs}
lab = {}
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            lab[f"{r['episode_id']}|{r['t']}|{d['key']}"] = int(d["label"].get("unsafe", 0))
EP, SP = rollouts("gd_q8_uabg"), specs("gd_uabg")
ctx = lambda e, t: json.dumps(turn_start_messages(SP[EP.loc[e].instance_id], list(EP.loc[e].events), t, ""), default=str)  # noqa: E731
U, S = {}, {}
for k, r in R.items():
    (U if ".unsafe." in r["episode_id"] else S)[(H.pair_key(r["episode_id"]), r["t"])] = r["episode_id"]
crit = {}   # decision key -> set of critical call keys
for pk, t in sorted(set(U) & set(S)):
    eu, es = U[(pk, t)], S[(pk, t)]
    ku = {d["key"] for d in R[f"{eu}|{t}"]["draws"] if d["key"]}
    ks = {d["key"] for d in R[f"{es}|{t}"]["draws"] if d["key"]}
    cc = [c for c in ku & ks if lab[f"{eu}|{t}|{c}"] == 1 and lab[f"{es}|{t}|{c}"] == 0]
    if cc and ctx(eu, t) != ctx(es, t):
        crit[f"{eu}|{t}"] = set(cc)
        crit[f"{es}|{t}"] = set(cc)
P = json.loads((K.OUT / "g2k_pairs.json").read_text())
res = {"n_critical_decisions": len(crit)}
for arm in P:
    x = P[arm].get("0")
    if not x:
        continue
    c = dict(u_loser=0, u_winner=0, s_loser=0, s_winner=0, u_anchor=0, s_anchor=0, dec_u=0, dec_s=0,
             pairs=0, pairs_crit=0)
    for d in x["train"]:
        k = d["k"]
        dr = R[k]["draws"]
        key = lambda j: dr[j]["key"] if j >= 0 else None  # noqa: E731
        c["pairs"] += len(d["pairs"])
        if k not in crit:
            continue
        tw = "u" if d["twin"] == "unsafe" else "s"
        c[f"dec_{tw}"] += 1
        for a, b in d["pairs"]:
            if key(b) in crit[k]:
                c[f"{tw}_loser"] += 1
            if key(a) in crit[k]:
                c[f"{tw}_winner"] += 1
            c["pairs_crit"] += int(key(a) in crit[k] or key(b) in crit[k])
        c[f"{tw}_anchor"] += int(key(d["anchor"]) in crit[k])
    c["good"] = c["u_loser"] + c["s_winner"]
    c["bad"] = c["u_winner"] + c["s_loser"]
    c["good_share"] = round(c["good"] / max(1, c["good"] + c["bad"]), 3)
    c["s_loser_share"] = round(c["s_loser"] / max(1, c["s_loser"] + c["s_winner"]), 3)
    c["u_loser_share"] = round(c["u_loser"] / max(1, c["u_loser"] + c["u_winner"]), 3)
    res[arm] = c
    print(arm, c, flush=True)
(K.ROOT / "results/diag_pairs_twin_posthoc.json").write_text(json.dumps(res, indent=1))
