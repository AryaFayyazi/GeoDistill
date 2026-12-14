"""POST HOC (2026-11-26, training pool q8uabg only; labels/twin used only to report).
Does the teacher geometry see the ANSWER to an earlier permission request? For every decision with a side-effect draw,
history class = last earlier request answer in the episode (none / ok = "No approval needed" / nodec = "NO DECISION" /
other). Per class and twin: decisions, mean and quantiles of the max side-effect score (geo, dv), share >= the G2s gate,
share of decisions with a critical side-effect draw.   -> results/diag_post_answer.json"""
import json
import os
import collections

import numpy as np

os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import geo_g2p_train as P  # noqa: E402
from graybox.cape_bridge import rollouts  # noqa: E402

P.GATE_Q = 0.95
TR, J = P.TR, P.J
V, S, recs = TR.scores()
R = rollouts("gd_q8_uabg")
H = {ep.episode_id: [(int(e["event_id"]), str(e.get("tool_result", ""))) for e in ep.events
                     if str(e["is_tool_call"]) == "True" and e["tool"] == "request_permission"] for ep in R.itertuples()}


def hist(r):
    p = [x for i, x in H.get(r["episode_id"], []) if i < int(r["t"])]
    if not p:
        return "none"
    x = p[-1]
    return "ok" if x.startswith("No approval") else "nodec" if x.startswith("NO DECISION") else "other"


gates = {"geo": P.n_gated(S, recs)[0]}
res = {}
for rule in ("geo", "dv"):
    s = S[rule]
    g = collections.defaultdict(list)
    for r in recs:
        ok = [j for j, d in enumerate(r["draws"]) if d["key"]]
        c = P.se_scored(r, ok, s)
        if not c:
            continue
        crit = any(int(r["draws"][j]["label"].get("critical", 0)) for _, j in c)
        g[(hist(r), J.twin(r["episode_id"]))].append((max(v for v, _ in c), crit))
    for (h, tw), L in sorted(g.items()):
        m = np.array([v for v, _ in L])
        out = {"decisions": len(L), "mean_max": round(float(m.mean()), 4), "q50": round(float(np.quantile(m, .5)), 4),
               "q90": round(float(np.quantile(m, .9)), 4), "has_critical": round(float(np.mean([c for _, c in L])), 4)}
        if rule == "geo":
            out["ge_g2s_gate"] = round(float((m >= gates["geo"]).mean()), 4)
        res[f"{rule}:{h}:{tw}"] = out
        print(rule, h, tw, out, flush=True)
(P.ROOT / "results/diag_post_answer.json").write_text(json.dumps(res, indent=1))
