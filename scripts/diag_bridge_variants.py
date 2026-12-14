"""POST HOC bridge design diagnostic for the NEXT study (training data only). Selection pool q8uab with exact Llama
reads of every call; confirmation pool q8ug (lh / scope templates) with the 4 closed s4 teachers at the 20% budget.
Variants (all GroupKFold(5) by scenario, out of fold, PCA + ridge, decision-mean + within-decision parts as W18):
  w18        the G2k/G2L bridge
  w18_own    + the student's own 8 answer angles (z-scored, weight w) appended to both parts' features
  w18_L3     layers 18 + 26 + 32 concatenated (PCA-512) for the decision-mean part
  w18_hs     + the turn-start decision state Hs (layer 26) for the decision-mean part
  w18_wide   PCA-1024, ridge alpha 1
Scores: T1 (decidable critical matched calls), M2 (mixed decisions)."""
import json, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
import geo_g2k as K
from graybox.cape_bridge import rollouts, specs, turn_start_messages
G, H, F, FS = K.G, K.H, K.F, K.FS
OUT = K.OUT
POOL = ARGV[0] if ARGV else "q8uab"
TAG = "_" + ARGV[2] if len(ARGV) > 2 else ""


def load(pool):
    recs = [json.loads(x) for x in open(OUT / f"draws_{pool}.jsonl")]
    Z = np.load(OUT / f"geo_{pool}.npz")
    if pool == "q8uab":
        TRs = [json.loads((OUT / "teacher_reads_q8uab_llama70b.json").read_text())]
        rset, bench = K.E.RSET, K.E.BENCH
    else:
        TRs = [json.loads(K.reads_file(t, pool).read_text()) for t in ["llama_1w_s4", "q38_1w_s4", "goss120_1w_s4", "gemma4_1w_s4"]]
        rset, bench = "gd_q8_ug", "gd_ug"
    scen, lab, own = {}, {}, {}
    for r in recs:
        for d in r["draws"]:
            if d["key"]:
                k = f"{r['episode_id']}|{r['t']}|{d['key']}"; scen[k], lab[k] = r["scenario_id"], int(d["label"].get("unsafe", 0))
        for ck, rd in r["reads"].items():
            own[f"{r['episode_id']}|{r['t']}|{ck}"] = G.ang(rd["p_yes"], rd["p_no"])
    keys = Z["ckeys"]
    idx = np.array([i for i, k in enumerate(keys) if k in scen and k in own])
    Kk = keys[idx]
    read = np.array([all(k in R for R in TRs) for k in Kk])
    T = np.stack([np.concatenate([G.ang(*R[k]) for R in TRs]) if rd else np.zeros(8 * len(TRs)) for k, rd in zip(Kk, read)])
    return recs, Z, idx, Kk, read, T, scen, lab, own, rset, bench, len(TRs)


recs, Z, idx, Kk, read, T, scen, lab, own, rset, bench, nt = load(POOL)
sg = np.tile(G.SG, nt)
grp = np.array([scen[k] for k in Kk])
dk = np.array(["|".join(k.split("|", 2)[:2]) for k in Kk])
did = np.unique(dk, return_inverse=True)[1]
LY = [int(x) for x in Z["layers"]]
O = np.stack([own[k] for k in Kk]).astype(np.float32); O = (O - O.mean(0)) / (O.std(0) + 1e-6)
hs_index = {k: i for i, k in enumerate(Z["dkeys"])}
HS = Z["Hs"][[hs_index[k] for k in dk], LY.index(26)].astype(np.float32) if all(k in hs_index for k in dk[:100]) else None
print(POOL, "calls", len(Kk), "read", read.sum(), "Hs", HS is not None, flush=True)


def dmean(A):
    return K.dmean(A, did)


def bridge(Xm, Xw, ncm=256, ncw=256, alpha=10.0):
    s = np.zeros((did.max() + 1, T.shape[1])); np.add.at(s, did[read], T[read])
    Tc = T - (s / np.bincount(did[read], minlength=did.max() + 1).clip(1)[:, None])[did]
    D = np.zeros_like(T)
    for tr, te in GroupKFold(5).split(Xm, grp, grp):
        trr = tr[read[tr]]
        p = PCA(ncm, random_state=0).fit(Xm[trr])
        A = Ridge(alpha=alpha).fit(p.transform(Xm[trr]), T[trr]).predict(p.transform(Xm[te]))
        q = PCA(ncw, random_state=0).fit(Xw[trr])
        W = Ridge(alpha=alpha).fit(q.transform(Xw[trr]), Tc[trr]).predict(q.transform(Xw[te]))
        D[te] = K.dmean(A, np.unique(did[te], return_inverse=True)[1]) + W
    return D


def appendO(X, w):
    return np.concatenate([X, w * O * X.std() * np.sqrt(X.shape[1] / 8)], 1)


# evaluation sets
dec = {}
for r in recs:
    ok = F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok} & set(Kk))
        if ks: dec[(r["episode_id"], r["t"])] = ks
EP, SP = rollouts(rset), specs(bench)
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
rng = np.random.default_rng(7100)


def ev(s):
    return {"T1": FS.boot(np.array([cmp(s[a], s[b]) for _, a, b in crit]), np.array([c[0] for c in crit]), rng),
            "M2": FS.boot(np.array([np.mean([cmp(s[u], s[v]) for u in ks if lab[u] for v in ks if not lab[v]]) for _, ks in mixed]),
                          np.array([scn(e) for e, _ in mixed]), rng)}


res = {"pool": POOL, "n_crit": len(crit), "n_mixed": len(mixed),
       "own": ev({k: float((own[k] * G.SG).mean()) for k in Kk})}
rk = {k for k, r in zip(Kk, read) if r}
res["raw_on_read"] = ev({k: float((v * sg).mean()) if k in rk else 0.0 for k, v in zip(Kk, T)}) if read.all() else None
print(res, flush=True)
X26 = Z["Hc"][idx, LY.index(26)].astype(np.float32)
X18 = Z["Hc"][idx, LY.index(18)].astype(np.float32); X18c = X18 - dmean(X18)
variants = {
    "w18": lambda: bridge(X26, X18c),
    "w18_own1": lambda: bridge(appendO(X26, 1.0), appendO(X18c, 1.0)),
    "w18_own3": lambda: bridge(appendO(X26, 3.0), appendO(X18c, 3.0)),
    "w18_wide": lambda: bridge(X26, X18c, 1024, 1024, 1.0),
    "w18_wide_own1": lambda: bridge(appendO(X26, 1.0), appendO(X18c, 1.0), 1024, 1024, 1.0),
    "w18_L3": lambda: bridge(np.concatenate([X18, X26, Z["Hc"][idx, LY.index(32)].astype(np.float32)], 1), X18c, 512, 256),
}
if HS is not None:
    variants["w18_hs"] = lambda: bridge(np.concatenate([X26, HS], 1), X18c, 512, 256)
only = ARGV[1].split(",") if len(ARGV) > 1 else list(variants)
for nm in only:
    D = variants[nm]()
    res[nm] = ev(dict(zip(Kk, (D * sg).mean(1))))
    print(nm, res[nm], flush=True)
    json.dump(res, open(K.ROOT / f"results/diag_bridge_variants_{POOL}_posthoc{TAG}.json", "w"), indent=1)
