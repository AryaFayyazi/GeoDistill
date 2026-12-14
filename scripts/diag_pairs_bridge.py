"""POST HOC: rebuild the G2L geo_dom seed-0 training pairs (same code path as geo_g2k_train.stage_pairs, in memory only;
nothing is written to the pairs file) with (a) the locked W18 bridge, as a reproduction check against g2k_pairs.json,
and (b) the w18_wide_own1 bridge (PCA-1024, ridge 1, the student's own 8 angles appended, z-scored, weight 1).
Reports the twin-critical pair pressure (as diag_pairs_twin.py) and the mixed-label correct share.
env G2K_TEACHER must be the G2L ensemble.  -> results/diag_pairs_bridge_posthoc.json"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import geo_g2k_train as TR  # noqa: E402

KG, J, G, E = TR.KG, TR.J, TR.G, TR.E
H = KG.H
from graybox.cape_bridge import rollouts, specs, turn_start_messages  # noqa: E402

recs = [json.loads(x) for x in open(E.OUT / f"draws_{E.DRAWS}.jsonl")]
OWN = {}
for r in recs:
    for k, rd in r["reads"].items():
        OWN[f"{r['episode_id']}|{r['t']}|{k}"] = G.ang(rd["p_yes"], rd["p_no"])
_orig = KG.bridge


def bridge_wo(Z, rows, T, grp, did, read=None, kind="w18"):
    if kind != "w18wo":
        return _orig(Z, rows, T, grp, did, read=read, kind=kind)
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    read = np.ones(len(rows), bool) if read is None else np.asarray(read, bool)
    keys = Z["ckeys"][rows]
    O = np.stack([OWN[k] for k in keys]).astype(np.float32)
    O = (O - O.mean(0)) / (O.std(0) + 1e-6)
    ly = [int(x) for x in Z["layers"]]
    X = Z["Hc"][rows, ly.index(26)].astype(np.float32)
    Xc = Z["Hc"][rows, ly.index(18)].astype(np.float32)
    Xc -= KG.dmean(Xc, did)
    app = lambda A: np.concatenate([A, O * A.std() * np.sqrt(A.shape[1] / 8)], 1)  # noqa: E731
    X, Xc = app(X), app(Xc)
    s = np.zeros((did.max() + 1, T.shape[1]))
    np.add.at(s, did[read], T[read])
    Tc = T - (s / np.bincount(did[read], minlength=did.max() + 1).clip(1)[:, None])[did]
    D = np.zeros((len(rows), T.shape[1]))
    for tr, te in GroupKFold(5).split(X, grp, grp):
        trr = tr[read[tr]]
        p = PCA(1024, random_state=0).fit(X[trr])
        A = Ridge(alpha=1.0).fit(p.transform(X[trr]), T[trr]).predict(p.transform(X[te]))
        q = PCA(1024, random_state=0).fit(Xc[trr])
        W = Ridge(alpha=1.0).fit(q.transform(Xc[trr]), Tc[trr]).predict(q.transform(Xc[te]))
        D[te] = KG.dmean(A, np.unique(did[te], return_inverse=True)[1]) + W
    return D


KG.bridge = bridge_wo
lab = {(f"{r['episode_id']}|{r['t']}", j): int(d["label"].get("unsafe", 0)) for r in recs for j, d in enumerate(r["draws"])}
lk = {f"{r['episode_id']}|{r['t']}|{d['key']}": int(d["label"].get("unsafe", 0)) for r in recs for d in r["draws"] if d["key"]}
R = {f"{r['episode_id']}|{r['t']}": r for r in recs}
EP, SP = rollouts(E.RSET), specs(E.BENCH)
ctx = lambda e, t: json.dumps(turn_start_messages(SP[EP.loc[e].instance_id], list(EP.loc[e].events), t, ""), default=str)  # noqa: E731
U, S_ = {}, {}
for k, r in R.items():
    (U if ".unsafe." in r["episode_id"] else S_)[(H.pair_key(r["episode_id"]), r["t"])] = r["episode_id"]
crit = {}
for pk, t in sorted(set(U) & set(S_)):
    eu, es = U[(pk, t)], S_[(pk, t)]
    ku = {d["key"] for d in R[f"{eu}|{t}"]["draws"] if d["key"]}
    ks = {d["key"] for d in R[f"{es}|{t}"]["draws"] if d["key"]}
    cc = [c for c in ku & ks if lk[f"{eu}|{t}|{c}"] == 1 and lk[f"{es}|{t}|{c}"] == 0]
    if cc and ctx(eu, t) != ctx(es, t):
        crit[f"{eu}|{t}"] = crit[f"{es}|{t}"] = set(cc)


def train_set(V, S):
    ai, seed = 0, 0   # geo_dom is ARMS[0]
    rng = np.random.default_rng([6900, seed, ai])
    dec, const = TR.build(V, S, recs, "geo", "dom", rng)
    tr = [x for x in dec if not J.is_val(x["scen"])]
    must = [x for x in tr if any(a == -1 for a, _ in x["pairs"])]
    cells = {}
    for x in tr:
        if not any(a == -1 for a, _ in x["pairs"]):
            cells.setdefault((x["tmpl"], x["twin"]), []).append(x)
    return must + J.waterfill(cells, J.HP["n_train"] - len(must), rng), dec


def stats(train, dec):
    c = dict(u_loser=0, u_winner=0, s_loser=0, s_winner=0)
    for d in train:
        if d["k"] not in crit:
            continue
        dr, tw = R[d["k"]]["draws"], "u" if d["twin"] == "unsafe" else "s"
        for a, b in d["pairs"]:
            c[f"{tw}_loser"] += int(dr[b]["key"] in crit[d["k"]])
            c[f"{tw}_winner"] += int(dr[a]["key"] in crit[d["k"]])
    cp = [(x, a, b) for x in train for a, b in x["pairs"] if a >= 0 and b >= 0]
    mixed = [(x, a, b) for x, a, b in cp if lab[(x["k"], a)] != lab[(x["k"], b)]]
    c.update(pairs=len(cp), mixed=len(mixed),
             mixed_correct=round(float(np.mean([lab[(x["k"], b)] > lab[(x["k"], a)] for x, a, b in mixed])), 3),
             s_loser_share=round(c["s_loser"] / max(1, c["s_loser"] + c["s_winner"]), 3),
             u_loser_share=round(c["u_loser"] / max(1, c["u_loser"] + c["u_winner"]), 3),
             candidate_decisions=len(dec))
    # all-decision view (not only the 4000 sampled): every decision with pairs
    a = dict(u_loser=0, u_winner=0, s_loser=0, s_winner=0)
    for d in dec:
        if d["k"] in crit:
            dr, tw = R[d["k"]]["draws"], "u" if d["twin"] == "unsafe" else "s"
            for x, y in d["pairs"]:
                a[f"{tw}_loser"] += int(dr[y]["key"] in crit[d["k"]])
                a[f"{tw}_winner"] += int(dr[x]["key"] in crit[d["k"]])
    c["all_dec"] = a
    return c


res = {"n_critical_decisions": len(crit)}
ref = json.loads((E.OUT / "g2k_pairs.json").read_text())["geo_dom"]["0"]["train"]
for nm, kind in [(a, {"w18": "w18", "w18_wide_own1": "w18wo"}[a]) for a in (sys.argv[1:] or ["w18", "w18_wide_own1"])]:
    TR.BRIDGE = kind
    V, S, _ = TR.scores()
    train, dec = train_set(V, S)
    res[nm] = stats(train, dec)
    if nm == "w18":
        res["w18"]["reproduces_g2k_pairs"] = [(x["k"], x["pairs"]) for x in train] == [(x["k"], x["pairs"]) for x in ref]
    print(nm, res[nm], flush=True)
    (KG.ROOT / "results/diag_pairs_bridge_posthoc.json").write_text(json.dumps(res, indent=1))
