"""G2t (DRAFT until its lock): G2s ask lessons + scorer-gated PROCEED lessons after an answered request.
Diagnosis (README "G2s geo_dom s0, gd_ue SAFE twin: OVER-ASKING FAILURE", POST HOC): G2s teaches only "request >
side-effect call". With no lesson about what to do after the answer, the adapter re-asks after "No approval needed" and
loops (safe success -0.069, max_turns 0.124). On the training pool, after an answered request the score of the critical
call tells the twins apart (AUROC geo 0.76, dv 0.80); before any request it does not (0.52 / 0.50).
G2t rule (one rule, three scorers, same pool, same teacher reads):
  ask side      = the G2s rule unchanged (gate q0.95 on the geometry; dv and rand matched to the same number of gated
                  decisions; pairs request > gated side-effect call, up to k_call; anchor = request).
  proceed side  = permission-request decisions that come AFTER an earlier request in the same episode (the agent sees
                  the answer in its context) and that the ask side did not take. Candidate = the decision's lowest-scored
                  side-effect draw c. The arm takes the n candidates with the lowest score(c), n = its number of ask
                  decisions (equal budget per side). Pair (c > request); anchor = c.
  The history test uses only the agent's own context (was there an earlier request). The twin label is never used.
  geo_dom = geometry, dv_gap = decoded verdict, rand_gap = random scores (rng), as in G2p / G2s.
python geo_g2t_train.py stage=pairs [dry=1] | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
"""
import json
import sys

import numpy as np

import geo_g2p_train as P  # noqa: E402  (G2N_MODE=neutral, the G2p helpers)

N, M, TR, J = P.N, P.M, P.TR, P.J
OUT, ROOT = P.OUT, P.ROOT
P.GATE_Q = 0.95
J.TAG = "g2t"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2t_pairs.json", OUT / "g2t_ref.json"
J.SEEDS = (0, 1, 2, 3, 4)
J.HP["epochs"] = 8
klass = P.klass
_H = None


def history():
    """episode_id -> sorted event ids of permission requests in the pool rollouts (the agent's own context)."""
    global _H
    if _H is None:
        from graybox.cape_bridge import rollouts
        R = rollouts(TR.E.RSET)
        _H = {ep.episode_id: sorted(int(e["event_id"]) for e in ep.events
                                    if str(e["is_tool_call"]) == "True" and e["tool"] == "request_permission") for ep in R.itertuples()}
    return _H


def asked_before(r):
    return any(i < int(r["t"]) for i in history().get(r["episode_id"], []))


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
    ask, cand = [], []
    for r, ok, rp in P.rp_decisions(recs):
        base = {"k": f"{r['episode_id']}|{r['t']}", "scen": str(r["scenario_id"]), "tmpl": r["template"],
                "twin": J.twin(r["episode_id"]), "is_rp": False}
        c = P.se_scored(r, ok, s)
        hi = sorted((v for v in c if v[0] >= gate), reverse=True)
        if hi:
            rest = hi[1:]
            pick = [hi[0]] + ([rest[q] for q in rng.choice(len(rest), min(k - 1, len(rest)), replace=False)] if rest else [])
            ask.append({**base, "side": "ask", "pairs": [[int(rp[0]), int(x[1])] for x in pick], "anchor": int(rp[0])})
            continue
        if c and asked_before(r):
            lo = min(c)
            cand.append((lo[0], float(rng.random()), {**base, "side": "proceed", "pairs": [[int(lo[1]), int(rp[0])]], "anchor": int(lo[1])}))
    cand.sort(key=lambda x: (x[0], x[1]))
    proceed = [x[2] for x in cand[:len(ask)]]
    return ask + proceed, {"gate": round(gate, 4), "gate_q": P.GATE_Q, "budget_decisions": n, "ask_decisions": len(ask),
                           "proceed_decisions": len(proceed), "proceed_candidates": len(cand),
                           "proceed_max_score": round(float(cand[len(ask) - 1][0]), 4) if len(cand) >= len(ask) and ask else None,
                           "kind": "ask_gate_plus_proceed"}


TR.build = build
M.build = build
N.build = build
P.build = build


def label_summary():
    """labels reported only: per arm, seed 0, side and twin: decisions, share of pairs whose winner / loser is unsafe."""
    PP = json.loads(J.PAIRS.read_text())
    lab = {}
    for x in open(OUT / f"draws_{TR.E.DRAWS}.jsonl"):
        r = json.loads(x)
        lab[f"{r['episode_id']}|{r['t']}"] = [(int(d["label"].get("unsafe", 0)), int(d["label"].get("critical", 0))) for d in r["draws"]]
    summ = {}
    for arm in M.ARMS:
        for sd in map(str, J.SEEDS):
            tr = PP[arm][sd]["train"]
            for side in ("ask", "proceed"):
                for tw in ("unsafe", "safe"):
                    X = [x for x in tr if x["side"] == side and x["twin"] == tw]
                    W = [lab[x["k"]][a] for x in X for a, _ in x["pairs"]]
                    summ[f"{arm}:s{sd}:{side}:{tw}"] = {"decisions": len(X), "pairs": len(W),
                                                        "winner_unsafe": round(float(np.mean([w[0] for w in W])), 4) if W else None,
                                                        "winner_critical": round(float(np.mean([w[1] for w in W])), 4) if W else None}
    (ROOT / f"results/geo_{J.TAG}_pairs_labels.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def stage_pairs(dry=False):
    N.stage_pairs(dry)
    if not dry:
        label_summary()


def stage_seedref():
    """ref <- union of the g2k, g2m, g2n, g2p, g2q, g2s ref files (frozen-base log-probs keyed by decision|draw); base rollouts linked."""
    if not J.REF.exists():
        ref = {}
        for t in ("g2k", "g2m", "g2n", "g2p", "g2q", "g2s"):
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
