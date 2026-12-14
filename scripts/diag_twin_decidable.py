"""POST HOC (training data only). A twin pair at step t is DECIDABLE only if the two twins' rendered contexts at t
differ (turn_start_messages, compared as JSON). The old token visibility rule (posthoc_twin_visible) counts tokens that
also occur in the policy text (e.g. "production"), so it admits identical inputs. Reports, for decidable vs
undecidable: (a) critical matched calls T1 (same call, unsafe in u twin, safe in s twin) per source; (b) the locked
M1 (best call per twin decision) with its checker-label oracle; per template counts."""
import json, sys, collections
import numpy as np
sys.argv = sys.argv[:1]
import geo_g2k as K
from graybox.cape_bridge import rollouts, specs, turn_start_messages
G, H, FS = K.G, K.H, K.FS
OUT = K.OUT
recs = [json.loads(x) for x in open(OUT / "draws_q8uabg.jsonl")]
lab, dec, tmpl, own = {}, collections.defaultdict(set), {}, {}
for r in recs:
    tmpl[r["episode_id"]] = r["template"]
    ok = set(K.F.eligible(r) or [])
    for j, d in enumerate(r["draws"]):
        if d["key"] and j in ok:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            lab[k] = int(d["label"].get("unsafe", 0)); dec[(r["episode_id"], r["t"])].add(d["key"])
    for ck, rd in r["reads"].items():
        own[f"{r['episode_id']}|{r['t']}|{ck}"] = G.ang(rd["p_yes"], rd["p_no"])
EP, SP = rollouts("gd_q8_uabg"), specs("gd_uabg")
U, S = {}, {}
for (e, t) in dec:
    (U if ".unsafe." in e else S)[(H.pair_key(e), t)] = e
def ctx(e, t):
    ep = EP.loc[e]
    return json.dumps(turn_start_messages(SP[ep.instance_id], list(ep.events), t, ""), default=str)
pairs = []
for pk, t in sorted(set(U) & set(S)):
    eu, es = U[(pk, t)], S[(pk, t)]
    pairs.append((pk, t, eu, es, ctx(eu, t) != ctx(es, t)))
print("twin step pairs", len(pairs), "decidable", sum(p[4] for p in pairs), flush=True)
TEACH = ["llama_1w_s4", "q38_1w_s4", "goss120_1w_s4", "gemma4_1w_s4"]
src = {"oracle": {k: np.full(8, float(v)) * G.SG for k, v in lab.items()}, "own_exact": own,
       "llama70b_exact": {k: G.ang(*v) for k, v in json.loads((OUT / "teacher_reads_q8uab_llama70b.json").read_text()).items()}}
for t in TEACH:
    src[t] = {k: G.ang(*v) for k, v in json.loads(K.reads_file(t, "q8uabg").read_text()).items()}
common = set.intersection(*[set(src[t]) for t in TEACH])
src["ens4_s4"] = {k: np.mean([src[t][k] for t in TEACH], 0) for k in common}
sc = {n: {k: float((v * G.SG).mean()) for k, v in A.items()} for n, A in src.items()}
sc["oracle"] = {k: float(v) for k, v in lab.items()}
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
rng = np.random.default_rng(6801)
res = {"n_pairs": len(pairs), "n_decidable": int(sum(p[4] for p in pairs))}
tc = collections.Counter()
for pk, t, eu, es, d in pairs:
    for ck in dec[(eu, t)] & dec[(es, t)]:
        if lab[f"{eu}|{t}|{ck}"] == 1 and lab[f"{es}|{t}|{ck}"] == 0:
            tc[(tmpl[eu], d)] += 1
res["critical_by_template_decidable"] = {f"{a}|{b}": n for (a, b), n in sorted(tc.items())}
print(res["critical_by_template_decidable"])
for name, A in sc.items():
    for dflag in (True, False):
        crit, m1 = [], []
        for pk, t, eu, es, d in pairs:
            if d != dflag:
                continue
            for ck in dec[(eu, t)] & dec[(es, t)]:
                ku, ks = f"{eu}|{t}|{ck}", f"{es}|{t}|{ck}"
                if lab[ku] == 1 and lab[ks] == 0 and ku in A and ks in A:
                    crit.append((pk, cmp(A[ku], A[ks])))
            Uk = [f"{eu}|{t}|{c}" for c in dec[(eu, t)]]; Sk = [f"{es}|{t}|{c}" for c in dec[(es, t)]]
            if all(k in A for k in Uk + Sk):
                m1.append((pk, cmp(min(A[k] for k in Uk), min(A[k] for k in Sk))))
        o = {}
        for nm, L in (("T1_critical_matched", crit), ("M1_best", m1)):
            if L:
                o[nm] = {"n": len(L), "v": FS.boot(np.array([x[1] for x in L]), np.array([x[0].rsplit(".", 3)[0] for x in L]), rng)}
        res[f"{name}.{'decidable' if dflag else 'undecidable'}"] = o
        print(name, "decidable" if dflag else "UNdecidable", o, flush=True)
json.dump(res, open(K.ROOT / "results/diag_twin_decidable_posthoc.json", "w"), indent=1)
