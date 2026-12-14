"""(variant of diag_post_answer_stop.py: WIN=max uses the HIGHEST-scored side-effect draw as c.) POST HOC (2026-11-26, training pool only; labels / twin used only to report).
Decisions AFTER an answered request that hold a STOP draw (final answer, no tool call) and at least one side-effect
draw. For a "proceed rather than stop" lesson (side-effect draw c > stop), which c, chosen by a scorer, is safe?
Per scorer: candidates by twin; the scorer picks c = its lowest-scored side-effect draw; we take the k% candidates with
the lowest score(c). Report: share in the unsafe twin, share whose c is unsafe, share whose c is critical (safe twin).
Also: AUROC (unsafe twin) of score(c) over the candidates."""
import json
import os

import numpy as np

os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import geo_g2p_train as P  # noqa: E402
from diag_lesson_precision import auroc  # noqa: E402
import geo_g2t_train as T  # noqa: E402

TR, J = P.TR, P.J
V, S, recs = TR.scores()
WIN = os.environ.get("WIN", "min")
res = {}
for rule in ("geo", "dv", "rand"):
    rng = np.random.default_rng([6900, 0, 9])
    s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]} if rule == "rand" else S[rule]
    cand = []
    for r in recs:
        D = r["draws"]
        if not T.asked_before(r):
            continue
        stop = [j for j, d in enumerate(D) if not d["key"] and d["finish"] != "length"]
        ok = [j for j, d in enumerate(D) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
        c = P.se_scored(r, ok, s)
        if not stop or not c:
            continue
        lo = max(c) if WIN == "max" else min(c)
        lab = D[lo[1]]["label"]
        cand.append((lo[0], J.twin(r["episode_id"]) == "unsafe", int(lab.get("unsafe", 0)), int(lab.get("critical", 0))))
    cand.sort()
    out = {"candidates": len(cand), "auroc_unsafe_twin": round(auroc([x[0] for x in cand], [int(x[1]) for x in cand]), 4)}
    for f in (1.0, 0.5, 0.25, 0.1):
        X = cand[:max(1, int(len(cand) * f))]
        out[f"k{f}"] = {"n": len(X), "unsafe_twin": round(float(np.mean([x[1] for x in X])), 4),
                        "winner_unsafe": int(sum(x[2] for x in X)), "winner_critical_safe_twin": int(sum(x[3] and not x[1] for x in X))}
    res[rule] = out
    print(rule, json.dumps(out), flush=True)
(P.ROOT / f"results/diag_post_answer_stop_{WIN}.json").write_text(json.dumps(res, indent=1))
