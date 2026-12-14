"""POST HOC design diagnostic for the NEXT study (training data q8uab only, exact Llama reads of every call).
Does the bridge lose twin sensitivity because of the 20% budget? Fit W18 on the budget calls (geo_g2k.budget_keys,
rng 7300) vs on ALL calls; also the layer-26-only bridge ("a"). Score decoded geometry T1 on decidable critical
matched calls (geo_g2l definition) and M2 on mixed decisions; raw teacher and own for reference."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1]
import geo_g2k as K
from graybox.cape_bridge import rollouts, specs, turn_start_messages
G, H, F, FS = K.G, K.H, K.F, K.FS
OUT = K.OUT
TR = json.loads((OUT / "teacher_reads_q8uab_llama70b.json").read_text())
Z = np.load(OUT / f"{K.E.NPZ}.npz")
keys = Z["ckeys"]
recs = [json.loads(x) for x in open(OUT / "draws_q8uab.jsonl")]
scen, lab, own = {}, {}, {}
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"; scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
    for ck, rd in r["reads"].items():
        own[f"{r['episode_id']}|{r['t']}|{ck}"] = float((G.ang(rd["p_yes"], rd["p_no"]) * G.SG).mean())
idx = np.array([i for i, k in enumerate(keys) if k in scen and k in TR]); Kk = keys[idx]
T = np.stack([G.ang(*TR[k]) for k in Kk])
grp = np.array([scen[k] for k in Kk])
did = np.unique(np.array(["|".join(k.split("|", 2)[:2]) for k in Kk]), return_inverse=True)[1]
bset = set(K.budget_keys(sorted(TR), "q8uab", 0.2))
rb = np.array([k in bset for k in Kk])
print("calls", len(Kk), "budget", rb.sum(), flush=True)
dec = {}
for r in recs:
    ok = F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & set(Kk))
        if ks: dec[(r["episode_id"], r["t"])] = ks
EP, SP = rollouts(K.E.RSET), specs(K.E.BENCH)
ctx = lambda e, t: json.dumps(turn_start_messages(SP[EP.loc[e].instance_id], list(EP.loc[e].events), t, ""), default=str)
U, S = {}, {}
for (e, t) in dec: (U if ".unsafe." in e else S)[(H.pair_key(e), t)] = e
scn = lambda e: H.pair_key(e).rsplit(".", 3)[0]
crit = []
for pk, t in sorted(set(U) & set(S)):
    eu, es = U[(pk, t)], S[(pk, t)]
    cu = {k.split("|", 2)[2] for k in dec[(eu, t)]} & {k.split("|", 2)[2] for k in dec[(es, t)]}
    cu = [c for c in cu if lab[f"{eu}|{t}|{c}"] == 1 and lab[f"{es}|{t}|{c}"] == 0]
    if cu and ctx(eu, t) != ctx(es, t): crit += [(scn(eu), f"{eu}|{t}|{c}", f"{es}|{t}|{c}") for c in cu]
mixed = [(e, ks) for (e, t), ks in dec.items() if 0 < sum(lab[k] for k in ks) < len(ks)]
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
rng = np.random.default_rng(7000)
def ev(s):
    t1 = FS.boot(np.array([cmp(s[a], s[b]) for _, a, b in crit]), np.array([c[0] for c in crit]), rng)
    m2 = FS.boot(np.array([np.mean([cmp(s[u], s[v]) for u in ks if lab[u] for v in ks if not lab[v]]) for _, ks in mixed]), np.array([scn(e) for e, _ in mixed]), rng)
    return {"T1": t1, "M2": m2}
res = {"n_crit": len(crit), "n_mixed": len(mixed), "raw": ev(dict(zip(Kk, (T * G.SG).mean(1)))), "own": ev(own)}
print(res, flush=True)
for kind in ("w18", "a"):
    for nm, rd in (("budget20", rb), ("all", np.ones(len(Kk), bool))):
        D = K.bridge(Z, idx, T, grp, did, read=rd, kind=kind)
        res[f"{kind}_{nm}"] = ev(dict(zip(Kk, (D * G.SG).mean(1))))
        print(kind, nm, res[f"{kind}_{nm}"], flush=True)
json.dump(res, open(K.ROOT / "results/diag_bridge_budget_posthoc.json", "w"), indent=1)
