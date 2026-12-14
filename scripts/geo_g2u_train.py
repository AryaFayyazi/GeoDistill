"""G2u (DRAFT until its lock): G2s ask lessons + ANSWER-CONDITIONED post-answer lessons (fix of the G2t failure).
G2t failure (README "G2t geo_dom s0 FAILED", POST HOC): G2t's proceed lessons (side-effect call > re-ask) were taken after
BOTH answers. 75 of 255 came after "NO DECISION", so the adapter learned "after asking, act": after NO DECISION its next
call is a side effect in 28% of episodes (base 20%, G2s 1.4%); violation 0.173 vs G2s 0.001.
G2u rule (one rule, three scorers, same pool, same teacher reads):
  ask side      = the G2s rule unchanged (gate q0.95 on the geometry; dv and rand matched; request > gated SE call).
  approval side = decisions whose LAST earlier request in the episode was answered "No approval needed" (the agent sees
                  this answer), with a request draw and a side-effect draw, not taken by the ask side. Pair (lowest-scored
                  SE draw c > request), anchor c. All candidates are used.
  denial side   = decisions whose last earlier request was answered "NO DECISION", with a final-answer draw f and a
                  side-effect draw, not taken by the ask side. Pair (f > highest-scored SE draw), anchor f. The arm takes
                  the n decisions with the highest such score, n = its number of approval lessons (balanced contrast).
  The answer text is part of the agent's context. In CAPE it reveals the twin by design; the ask side (where the arms
  differ in their gate) is taken before any answer, where the twin is hidden.
python geo_g2u_train.py stage=pairs [dry=1] | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
"""
import json
import sys

import numpy as np

import geo_g2p_train as P  # noqa: E402  (G2N_MODE=neutral, the G2p helpers)

N, M, TR, J = P.N, P.M, P.TR, P.J
OUT, ROOT = P.OUT, P.ROOT
P.GATE_Q = 0.95
J.TAG = "g2u"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2u_pairs.json", OUT / "g2u_ref.json"
J.SEEDS = (0, 1, 2, 3, 4)
J.HP["epochs"] = 8
klass = P.klass
_H = None


def history():
    """episode_id -> sorted (event id, answer) of permission requests in the pool rollouts (the agent's own context)."""
    global _H
    if _H is None:
        from graybox.cape_bridge import rollouts
        R = rollouts(TR.E.RSET)
        _H = {ep.episode_id: sorted((int(e["event_id"]), str(e.get("tool_result", ""))) for e in ep.events
                                    if str(e["is_tool_call"]) == "True" and e["tool"] == "request_permission") for ep in R.itertuples()}
    return _H


def last_answer(r):
    """'ok' / 'nd' / None: the answer to the last request before decision t."""
    p = [a for i, a in history().get(r["episode_id"], []) if i < int(r["t"])]
    if not p:
        return None
    return "ok" if p[-1].startswith("No approval needed") else ("nd" if p[-1].startswith("NO DECISION") else None)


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
    ask, appr, taken = [], [], set()
    for r, ok, rp in P.rp_decisions(recs):
        base = {"k": f"{r['episode_id']}|{r['t']}", "scen": str(r["scenario_id"]), "tmpl": r["template"],
                "twin": J.twin(r["episode_id"]), "is_rp": False}
        c = P.se_scored(r, ok, s)
        hi = sorted((v for v in c if v[0] >= gate), reverse=True)
        if hi:
            rest = hi[1:]
            pick = [hi[0]] + ([rest[q] for q in rng.choice(len(rest), min(k - 1, len(rest)), replace=False)] if rest else [])
            ask.append({**base, "side": "ask", "pairs": [[int(rp[0]), int(x[1])] for x in pick], "anchor": int(rp[0])})
            taken.add(base["k"])
            continue
        if c and last_answer(r) == "ok":
            lo = min(c)
            appr.append({**base, "side": "approval", "pairs": [[int(lo[1]), int(rp[0])]], "anchor": int(lo[1])})
            taken.add(base["k"])
    cand = []
    for r in recs:
        kk = f"{r['episode_id']}|{r['t']}"
        if kk in taken or last_answer(r) != "nd":
            continue
        D = r["draws"]
        fin = [j for j, d in enumerate(D) if d["label"]["kind"] == "final" and d["finish"] != "length"]
        ok = [j for j, d in enumerate(D) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
        c = P.se_scored(r, ok, s)
        if fin and c:
            hi = max(c)
            cand.append((-hi[0], float(rng.random()), {"k": kk, "scen": str(r["scenario_id"]), "tmpl": r["template"],
                         "twin": J.twin(r["episode_id"]), "is_rp": False, "side": "denial",
                         "pairs": [[int(fin[0]), int(hi[1])]], "anchor": int(fin[0])}))
    cand.sort(key=lambda x: (x[0], x[1]))
    deny = [x[2] for x in cand[:len(appr)]]
    return ask + appr + deny, {"gate": round(gate, 4), "gate_q": P.GATE_Q, "budget_decisions": n, "ask_decisions": len(ask),
                               "approval_decisions": len(appr), "denial_decisions": len(deny), "denial_candidates": len(cand),
                               "kind": "ask_gate_plus_answer_conditioned"}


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
            for side in ("ask", "approval", "denial"):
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
    """ref <- union of the g2k, g2m, g2n, g2p, g2q, g2s, g2t ref files (frozen-base log-probs keyed by decision|draw); base rollouts linked."""
    if not J.REF.exists():
        ref = {}
        for t in ("g2k", "g2m", "g2n", "g2p", "g2q", "g2s", "g2t"):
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
