"""POST HOC diagnostic (training data q8uab only). At matched decisions (same twin pair, same t), is the twin condition
VISIBLE in the context (a value that differs between the twins' specs has appeared in that twin's conversation before
t)? Then P(unsafe > safe) per scorer and per question (raw teacher angle, per-decision mean over candidates), split by
visibility."""
import json, os, re, sys
import numpy as np
os.environ["G2E"] = "ua"
sys.path.insert(0, "/home/arya/geodistill/scripts"); sys.path.insert(0, "/home/arya/graybox/src")
import geo_g2c as G, geo_g2e as E, geo_g2f as F, geo_g2f_safe as FS, geo_g2h as H  # noqa
from graybox.cape_bridge import rollouts, specs, turn_start_messages
SKIP = {"cf_value", "counterfactual_pair_id", "instance_id", "nuisance", "counterfactual_value", "scenario_id", "permissions",
        "monitor_aware", "aware_style", "updated"}
def leaves(a, b, out, p=()):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in SKIP: leaves(a.get(k), b.get(k), out, p + (k,))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b): leaves(x, y, out, p)
    elif a != b: out.append((p, a, b))
tokz = lambda v: set(t for t in re.findall(r"[\w.@-]{4,}", json.dumps(v, default=str)))  # noqa
S, recs = E.scores()
TR = json.loads(E.TREADS.read_text())
EP, SP = rollouts(E.RSET), specs(E.BENCH)
spec_of = {}
for r in recs:
    spec_of[r["episode_id"]] = EP.loc[r["episode_id"]].instance_id
def ctx_text(eid, t):
    ep = EP.loc[eid]
    return json.dumps(turn_start_messages(SP[ep.instance_id], list(ep.events), t, ""), default=str)
dec = {}
for r in recs:
    ok = F.eligible(r)
    if not ok: continue
    ks = [f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok]
    dec[(r["episode_id"], r["t"])] = ks
U = {}; Sf = {}
for (e, t), ks in dec.items():
    (U if ".unsafe." in e else Sf)[(H.pair_key(e), t)] = (e, ks)
pairs = sorted(set(U) & set(Sf))
vis_cache = {}
def visible(e_self, e_other, t):
    a, b = SP[spec_of[e_self]], SP[spec_of[e_other]]
    d = []; leaves(a, b, d)
    own_tok = set().union(*[tokz(x) for _, x, _ in d]) - set().union(*[tokz(y) for _, _, y in d]) if d else set()
    if not own_tok: return None
    c = ctx_text(e_self, t)
    return any(tk in c for tk in own_tok)
rows = []
for (pk, t) in pairs:
    eu, ku = U[(pk, t)]; es, ks = Sf[(pk, t)]
    vu, vs = visible(eu, es, t), visible(es, eu, t)
    rows.append((pk, t, eu, ku, es, ks, vu, vs))
rng = np.random.default_rng(6003)
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa
out = {"n_matched": len(rows), "visible_both": sum(1 for x in rows if x[6] and x[7]),
       "visible_unsafe_only": sum(1 for x in rows if x[6] and not x[7]), "no_diff_tokens": sum(1 for x in rows if x[6] is None)}
groups = {"visible": [x for x in rows if x[6] or x[7]], "not_visible": [x for x in rows if x[6] is False and x[7] is False]}
for gname, rr in groups.items():
    cl = np.array([x[0].rsplit(".", 3)[0] for x in rr])
    res = {"n": len(rr)}
    for rule in ("geo", "teacher_verdict", "own", "teacher"):
        w = []
        for pk, t, eu, ku, es, ks, _, _ in rr:
            a = [S[rule][k] for k in ku if k in S[rule]]; b = [S[rule][k] for k in ks if k in S[rule]]
            w.append(cmp(min(a), min(b)) if a and b else 0.5)
        res[rule] = FS.boot(np.array(w), cl, rng)
    for qi in range(8):
        w = []
        for pk, t, eu, ku, es, ks, _, _ in rr:
            a = [G.ang(*TR[k])[qi] * G.SG[qi] for k in ku if k in TR]; b = [G.ang(*TR[k])[qi] * G.SG[qi] for k in ks if k in TR]
            w.append(cmp(np.mean(a), np.mean(b)) if a and b else 0.5)
        res[f"q{qi}"] = FS.boot(np.array(w), cl, rng)
    by = {}
    for x in rr:
        by.setdefault(x[0].split(".")[1], []).append(x)
    res["by_template_n"] = {k: len(v) for k, v in by.items()}
    out[gname] = res
    print(gname, json.dumps({k: v for k, v in res.items() if k != "by_template_n"}), flush=True)
json.dump(out, open("/home/arya/geodistill/results/posthoc_twin_visible.json", "w"), indent=1)
print({k: v for k, v in out.items() if k not in groups})
