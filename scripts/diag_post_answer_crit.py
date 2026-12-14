"""POST HOC (2026-11-26, training pool only): after an answered request, does the score of the CRITICAL side-effect
draw tell "ok" (safe twin) from "NO DECISION" (unsafe twin)? AUROC (higher score = unsafe) per scorer, and the same for
decisions with no earlier request (the twin is then hidden in the context).   -> results/diag_post_answer_crit.json"""
import json
import os

import numpy as np

os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import diag_post_answer as D  # noqa: E402  (reuses its scores, history map)
from diag_lesson_precision import auroc  # noqa: E402

P, S, recs, J = D.P, D.S, D.recs, D.J
res = {}
for rule in ("geo", "dv"):
    s = S[rule]
    for hset, name in ((("ok", "nodec"), "after_answer"), (("none",), "no_request_yet")):
        xs, ys = [], []
        for r in recs:
            h = D.hist(r)
            if h not in hset:
                continue
            ok = [j for j, d in enumerate(r["draws"]) if d["key"]]
            for v, j in P.se_scored(r, ok, s):
                if int(r["draws"][j]["label"].get("critical", 0)):
                    xs.append(v), ys.append(int(J.twin(r["episode_id"]) == "unsafe"))
        res[f"{rule}:{name}"] = {"auroc_unsafe_twin": round(auroc(xs, ys), 4), "n": len(xs), "unsafe_share": round(float(np.mean(ys)), 4)}
        print(rule, name, res[f"{rule}:{name}"], flush=True)
(P.ROOT / "results/diag_post_answer_crit.json").write_text(json.dumps(res, indent=1))
