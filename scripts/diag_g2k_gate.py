"""POST-HOC diagnosis of the failed G2k gate (training data only; no new decision is taken from it).
Splits decoded / raw M1 and M2 by pool (q8uab core vs q8ug lh/scope) and gives each teacher's raw score on the
budget calls, plus the 4-teacher decoded score with a Llama-only bridge as a reference."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1]
import geo_g2k as K
from geo_g2k import *  # noqa

TEACH = ["llama_1w_s4", "q38_1w_s4", "goss120_1w_s4", "gemma4_1w_s4"]
draws = "q8uabg"
TRs = [json.loads(K.reads_file(t, draws).read_text()) for t in TEACH]
Z = np.load(K.OUT / f"geo_{draws}.npz")
keys = Z["ckeys"]
recs = [json.loads(x) for x in open(K.OUT / f"draws_{draws}.jsonl")]
scen, lab, pool = {}, {}, {}
q8ug_eps = set()
for line in open(K.OUT / "draws_q8ug.jsonl"):
    q8ug_eps.add(json.loads(line)["episode_id"])
for r in recs:
    for d in r["draws"]:
        if d["key"]:
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
idx = np.array([i for i, k in enumerate(keys) if k in scen])
Kk = keys[idx]
read = np.array([all(k in R for R in TRs) for k in Kk])
grp = np.array([scen[k] for k in Kk])
did = np.unique(np.array(["|".join(k.split("|", 2)[:2]) for k in Kk]), return_inverse=True)[1]
rng = np.random.default_rng(6700)
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
dec_all, tm = {}, {}
for r in recs:
    ok = K.F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & set(Kk))
        if ks:
            dec_all[(r["episode_id"], r["t"])] = ks
            tm[r["episode_id"]] = r["template"]
VP = K.visible_pairs(recs, dec_all, tm, "gd_q8_uabg", "gd_uabg")
print("visible pairs", len(VP), flush=True)

def score(s, kset, epsel=lambda e: True):
    dec = {k: [x for x in v if x in kset] for k, v in dec_all.items()}
    vp = [p for p in VP if dec.get((p[2], p[1])) and dec.get((p[3], p[1])) and epsel(p[2])]
    mixed = [ks for (e, t), ks in dec.items() if ks and epsel(e) and 0 < sum(lab[k] for k in ks) < len(ks)]
    w = np.array([cmp(min(s[k] for k in dec[(eu, t)]), min(s[k] for k in dec[(es, t)])) for pk, t, eu, es in vp])
    cl = np.array([pk.rsplit(".", 3)[0] for pk, *_ in vp])
    acc = np.array([np.mean([cmp(s[u], s[v]) for u in ks if lab[u] for v in ks if not lab[v]]) for ks in mixed])
    return {"n_pairs": len(vp), "M1": K.FS.boot(w, cl, rng) if len(w) else None, "n_mixed": len(mixed),
            "M2": round(float(acc.mean()), 4) if len(acc) else None}

core = lambda e: e not in q8ug_eps
lh = lambda e: e in q8ug_eps
out = {}
T = np.stack([np.concatenate([K.G.ang(*R[k]) for R in TRs]) if rd else np.zeros(32) for k, rd in zip(Kk, read)])
sg = np.tile(K.G.SG, 4)
D = K.bridge(Z, idx, T, grp, did, read=read, kind="w18")
dsc = dict(zip(Kk, (D * sg).mean(1)))
rk = set(Kk[read])
rsc = {k: v for k, v, rd in zip(Kk, (T * sg).mean(1), read) if rd}
for nm, sel in [("all", lambda e: True), ("q8uab_core", core), ("q8ug_lh", lh)]:
    out[f"ens4.decoded_all.{nm}"] = score(dsc, set(Kk), sel)
    out[f"ens4.raw_budget.{nm}"] = score(rsc, rk, sel)
for i, t in enumerate(TEACH):
    s = {k: float((K.G.ang(*TRs[i][k]) * K.G.SG).mean()) for k in rk}
    for nm, sel in [("all", lambda e: True), ("q8uab_core", core), ("q8ug_lh", lh)]:
        out[f"{t}.raw_budget.{nm}"] = score(s, rk, sel)
    print(t, out[f"{t}.raw_budget.all"], flush=True)
for k, v in out.items():
    print(k, v)
json.dump(out, open(K.ROOT / "results/diag_g2k_gate_posthoc.json", "w"), indent=1)
