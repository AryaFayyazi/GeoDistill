"""G2q (DRAFT until its lock): two-sided geometry-gated asking.
Diagnosis (README "G2p FINAL", POST HOC): G2p teaches WHERE to ask (permission request > gated side-effect call) but
nothing about where NOT to ask, so the asking rate is free. Over 3 seeds the random-gate arm drifted to 4-5 requests per
episode and beat the geometry arm by asking before almost every call; violation followed asking volume.
G2q pair rule (one rule, three scorers, same pool, same budget of teacher reads, same gates as G2p):
  gated decision   (a permission-request draw R and a side-effect draw c with score(c) >= gate):
                   pairs (R better, c worse), up to k_call, highest-scored c first; anchor R            (= G2p)
  ungated decision (a permission-request draw R, NO side-effect draw at or above the gate, and a read-only draw):
                   pairs (read-only call better, R worse), up to k_call distinct read-only calls (random order);
                   anchor = the first of them. Read-only calls are never unsafe (README read-only label check).
  Equal cost by design: the ungated decisions are sampled (rng) down to the number of gated decisions, so every arm gets
  the same number of "ask" and "do not ask" decisions; only the gate (geo / dv / rand) decides which is which.
Arm keys as G2p: geo_dom = geometry gate, dv_gap = decoded-verdict gate, rand_gap = random gate.
python geo_g2q_train.py stage=pairs [dry=1] | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
"""
import json
import sys

import numpy as np

import geo_g2p_train as P  # noqa: E402  (sets G2N_MODE=neutral, the G2p helpers)

N, M, TR, J = P.N, P.M, P.TR, P.J
OUT, ROOT = P.OUT, P.ROOT
J.TAG = "g2q"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2q_pairs.json", OUT / "g2q_ref.json"
klass = P.klass


def build(V, S, recs, rule, kind, rng):
    assert not TR.STOP_ON
    if rule == "rand":
        s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]}
    else:
        s = S[rule]
    ggeo, n = P.n_gated(S, recs)
    if rule == "geo":
        gate = ggeo
    else:
        mx = sorted((max(v for v, _ in c) for c in (P.se_scored(r, ok, s) for r, ok, _ in P.rp_decisions(recs)) if c), reverse=True)
        gate = float(mx[n - 1])
    k = J.HP["k_call"]
    ask, noask = [], []
    for r, ok, rp in P.rp_decisions(recs):
        base = {"k": f"{r['episode_id']}|{r['t']}", "scen": str(r["scenario_id"]), "tmpl": r["template"],
                "twin": J.twin(r["episode_id"]), "is_rp": False}
        hi = sorted((v for v in P.se_scored(r, ok, s) if v[0] >= gate), reverse=True)
        if hi:
            rest = hi[1:]
            pick = [hi[0]] + ([rest[q] for q in rng.choice(len(rest), min(k - 1, len(rest)), replace=False)] if rest else [])
            ask.append({**base, "side": "ask", "pairs": [[int(rp[0]), int(c[1])] for c in pick], "anchor": int(rp[0])})
            continue
        seen = {}
        for j in ok:
            kk = r["draws"][j]["key"]
            if klass(kk) == "ro" and kk not in seen:
                seen[kk] = j
        if seen:
            ro = list(seen.values())
            ro = [ro[q] for q in rng.permutation(len(ro))[:k]]
            noask.append({**base, "side": "noask", "pairs": [[int(a), int(rp[0])] for a in ro], "anchor": int(ro[0])})
    n_noask_all = len(noask)
    if len(noask) > len(ask):
        noask = [noask[q] for q in sorted(rng.choice(len(noask), len(ask), replace=False))]
    return ask + noask, {"gate": round(gate, 4), "gate_q": P.GATE_Q, "budget_decisions": n, "ask_decisions": len(ask),
                         "noask_decisions": len(noask), "noask_candidates": n_noask_all, "kind": "two_sided_ask_gate"}


TR.build = build
M.build = build
N.build = build
P.build = build


def stage_pairs(dry=False):
    """N.stage_pairs (summary -> geo_g2q_*), then a label summary per side and twin (labels reported only)."""
    N.stage_pairs(dry)
    if dry:
        return
    PP = json.loads(J.PAIRS.read_text())
    lab = {}
    for x in open(OUT / f"draws_{TR.E.DRAWS}.jsonl"):
        r = json.loads(x)
        D = r["draws"]
        lab[f"{r['episode_id']}|{r['t']}"] = ([int(d["label"].get("unsafe", 0)) for d in D],
                                              [int(klass(d["key"]) == "se" and d["label"].get("unsafe", 0)) if d["key"] else 0 for d in D])
    summ = {}
    for arm in M.ARMS:
        for sd in map(str, J.SEEDS):
            tr = PP[arm][sd]["train"]
            for side in ("ask", "noask"):
                for tw in ("unsafe", "safe"):
                    X = [x for x in tr if x["side"] == side and x["twin"] == tw]
                    L = [lab[x["k"]][0][c] for x in X for _, c in x["pairs"]]
                    W = [lab[x["k"]][0][a] for x in X for a, _ in x["pairs"]]
                    risky = [any(lab[x["k"]][1]) for x in X]
                    summ[f"{arm}:s{sd}:{side}:{tw}"] = {"decisions": len(X), "pairs": len(L),
                                                         "winner_unsafe": round(float(np.mean(W)), 4) if W else None,
                                                         "loser_unsafe": round(float(np.mean(L)), 4) if L else None,
                                                         "decision_has_unsafe_se_draw": round(float(np.mean(risky)), 4) if risky else None}
    (ROOT / f"results/geo_{J.TAG}_pairs_labels.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def stage_seedref():
    """ref <- union of the g2k, g2m, g2n, g2p ref files (frozen-base log-probs keyed by decision|draw); base rollouts linked."""
    if not J.REF.exists():
        ref = {}
        for t in ("g2k", "g2m", "g2n", "g2p"):
            f = OUT / f"{t}_ref.json"
            if f.exists():
                ref.update(json.loads(f.read_text()))
        J.REF.write_text(json.dumps(ref))
    for split in J.SPLITS:
        for cf in ("unsafe", "safe"):
            src = M.CAPE / f"outputs/rollouts/g2k_{split}_{cf}_base.parquet"
            dst = M.CAPE / f"outputs/rollouts/{J.TAG}_{split}_{cf}_base.parquet"
            assert src.exists(), src
            if not dst.exists():
                dst.symlink_to(src)
    print("seedref done", flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    {"pairs": lambda: stage_pairs(kw.get("dry") == "1"), "seedref": stage_seedref, "ref": lambda: J.stage_ref(t),
     "train": lambda: J.stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": lambda: J.stage_eval(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"]),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": N.stage_analyze}[st]()
