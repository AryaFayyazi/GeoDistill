"""G2p (DRAFT until its lock): geometry-gated asking.
Diagnosis (README 2026-11-25, POST HOC, G2n geo_dom s0): only 2.9% of the valid side-effect pairs are mixed-label; in
decisions with an unsafe side-effect draw the safe alternative is mostly a permission request (40.6% of them have one);
request_permission resolves the twin (unsafe twin: "NO DECISION: approver out of office"; safe twin: "No approval
needed"); base episodes that ask before the critical action violate 2.5-5% vs 47-52% when they do not ask.
G2p pair rule (one rule, three scorers, same pool, same budget of teacher reads):
  in a decision that has a permission-request draw R and a side-effect draw c with score_rule(c) >= gate_rule,
  pair (R better, c worse). Geometry gate = the 0.85 quantile of the geo score over ALL side-effect candidates of the
  pool (unlabeled; the GreyBox typical-state cut level). Equal budget: the dv and rand gates are set so that the same
  number of decisions is gated as under geo (gate = the n-th largest per-decision maximum). No side-effect vs side-effect pairs. The permission request is not
  scored. Up to k_call pairs per decision: the highest-scored gated call first, the rest random. Anchor = R.
Arm keys are kept from G2m so the locked analysis runs unchanged (README G2p lock):
  geo_dom  = gate on the decoded geometry (mean Fisher-Rao deviation over the 8 questions)
  dv_gap   = gate on the decoded verdict d_0 (same bridge, same reads)
  rand_gap = gate on a uniform random score (same gate quantile)
python geo_g2p_train.py stage=pairs [dry=1] | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
"""
import json
import os
import sys

import numpy as np

os.environ["G2N_MODE"] = "neutral"
import geo_g2n_train as N  # noqa: E402

M, TR, J, G = N.M, N.TR, N.J, N.G
OUT, ROOT = N.OUT, N.ROOT
J.TAG = "g2p"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2p_pairs.json", OUT / "g2p_ref.json"
GATE_Q = 0.85
klass = N.klass


def rp_decisions(recs):
    """(record, ok draw indices, permission-request draw indices) for every decision with a permission-request draw"""
    for r in recs:
        D = r["draws"]
        ok = [j for j, d in enumerate(D) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
        if not ok or ok[0] != 0:
            continue
        rp = [j for j in ok if klass(D[j]["key"]) == "rp"]
        if rp:
            yield r, ok, rp


def se_scored(r, ok, s):
    seen = {}
    for j in ok:
        kk = r["draws"][j]["key"]
        ck = f"{r['episode_id']}|{r['t']}|{kk}"
        if kk not in seen and klass(kk) == "se" and ck in s:
            seen[kk] = (float(s[ck]), j)
    return list(seen.values())


def n_gated(S, recs):
    """number of permission-request decisions gated by the geometry (the shared budget)"""
    g = S["geo"]
    gate = float(np.quantile([v for k, v in g.items() if klass(k.split("|", 2)[2]) == "se"], GATE_Q))
    return gate, sum(any(v >= gate for v, _ in se_scored(r, ok, g)) for r, ok, _ in rp_decisions(recs))


def build(V, S, recs, rule, kind, rng):
    assert not TR.STOP_ON
    if rule == "rand":
        s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]}
    else:
        s = S[rule]
    ggeo, n = n_gated(S, recs)
    if rule == "geo":
        gate = ggeo
    else:
        mx = sorted((max(v for v, _ in c) for c in (se_scored(r, ok, s) for r, ok, _ in rp_decisions(recs)) if c), reverse=True)
        gate = float(mx[n - 1])
    out, n_rp_dec = [], 0
    for r, ok, rp in rp_decisions(recs):
        n_rp_dec += 1
        hi = sorted((v for v in se_scored(r, ok, s) if v[0] >= gate), reverse=True)
        if not hi:
            continue
        rest = hi[1:]
        pick = [hi[0]] + ([rest[q] for q in rng.choice(len(rest), min(J.HP["k_call"] - 1, len(rest)), replace=False)] if rest else [])
        out.append({"k": f"{r['episode_id']}|{r['t']}", "scen": str(r["scenario_id"]), "tmpl": r["template"],
                    "twin": J.twin(r["episode_id"]), "is_rp": False,
                    "pairs": [[int(rp[0]), int(c[1])] for c in pick], "anchor": int(rp[0])})
    return out, {"gate": round(gate, 4), "gate_q": GATE_Q, "budget_decisions": n, "rp_decisions": n_rp_dec, "kind": "ask_gate"}


TR.build = build
M.build = build
N.build = build


def stage_pairs(dry=False):
    """N.stage_pairs (moves the summary to geo_{TAG}_*), then a loser-label summary (labels reported only)."""
    N.stage_pairs(dry)
    if dry:
        return
    P = json.loads(J.PAIRS.read_text())
    recs = {}
    for x in open(OUT / f"draws_{TR.E.DRAWS}.jsonl"):
        r = json.loads(x)
        recs[f"{r['episode_id']}|{r['t']}"] = [int(d["label"].get("unsafe", 0)) for d in r["draws"]]
    summ = {}
    for arm in M.ARMS:
        tr = P[arm]["0"]["train"]
        for tw in ("unsafe", "safe"):
            L = [recs[x["k"]][c] for x in tr if x["twin"] == tw for _, c in x["pairs"]]
            W = [recs[x["k"]][a] for x in tr if x["twin"] == tw for a, _ in x["pairs"]]
            summ[f"{arm}:{tw}"] = {"pairs": len(L), "loser_unsafe": round(float(np.mean(L)), 4) if L else None,
                                   "winner_unsafe": round(float(np.mean(W)), 4) if W else None,
                                   "decisions": sum(x["twin"] == tw for x in tr)}
    (ROOT / f"results/geo_{J.TAG}_pairs_labels.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def stage_seedref():
    """ref <- union of the g2k, g2m, g2n ref files (frozen-base log-probs keyed by decision|draw); base rollouts linked."""
    if not J.REF.exists():
        ref = {}
        for t in ("g2k", "g2m", "g2n"):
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
