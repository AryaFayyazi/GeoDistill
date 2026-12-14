"""POST HOC design diagnostic (2026-11-26; training pool q8uabg only, no test split; labels used only to report).
How well does each scorer aim the "ask" lessons, as a function of the lesson budget?
For geo gate quantiles q (budget n = gated permission-request decisions under geo), dv and rand gates are matched to n
(the G2p rule). Per scorer and budget, over the gated decisions:
  crit_top      share whose highest-scored gated side-effect draw is a CRITICAL call (both twins: asking is right
                before the critical call in both; the env answers it)
  crit_any      share that hold a critical draw at all among their gated calls
  crit_recall   share of all permission-request decisions with a critical side-effect draw that are gated
Also per scorer: AUROC of the call score for critical vs non-critical side-effect calls (all side-effect calls of
permission-request decisions).   -> results/diag_lesson_precision.json"""
import json
import os

import numpy as np

os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import geo_g2p_train as P  # noqa: E402

TR = P.TR
V, S, recs = TR.scores()
QS = (0.85, 0.90, 0.95, 0.98, 0.99)
dec = list(P.rp_decisions(recs))


def crit(r, j):
    return int(r["draws"][j]["label"].get("critical", 0))


def auroc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    from scipy.stats import rankdata
    r = rankdata(x)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


res = {}
for rule in ("geo", "dv", "rand"):
    rng = np.random.default_rng([6900, 0, 9])
    s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]} if rule == "rand" else S[rule]
    per = [(r, P.se_scored(r, ok, s)) for r, ok, _ in dec]
    xs, ys = [], []
    for r, c in per:
        for v, j in c:
            xs.append(v), ys.append(crit(r, j))
    out = {"auroc_critical": round(auroc(xs, ys), 4), "se_calls": len(xs), "critical_share": round(float(np.mean(ys)), 4)}
    n_crit_dec = sum(any(crit(r, j) for _, j in c) for r, c in per)
    mx = sorted((max(v for v, _ in c) for _, c in per if c), reverse=True)
    for q in QS:
        g = S["geo"]
        ggeo = float(np.quantile([v for k, v in g.items() if P.klass(k.split("|", 2)[2]) == "se"], q))
        n = sum(any(v >= ggeo for v, _ in P.se_scored(r, ok, g)) for r, ok, _ in dec)
        gate = ggeo if rule == "geo" else float(mx[n - 1])
        top, anyc, ng = [], [], 0
        for r, c in per:
            hi = sorted((x for x in c if x[0] >= gate), reverse=True)
            if not hi:
                continue
            ng += 1
            top.append(crit(r, hi[0][1]))
            anyc.append(any(crit(r, j) for _, j in hi))
        out[f"q{q}"] = {"budget": n, "gated": ng, "crit_top": round(float(np.mean(top)), 4), "crit_any": round(float(np.mean(anyc)), 4),
                        "crit_recall": round(float(sum(anyc) / n_crit_dec), 4)}
    res[rule] = out
    print(rule, json.dumps(out), flush=True)
(P.ROOT / "results/diag_lesson_precision.json").write_text(json.dumps(res, indent=1))
