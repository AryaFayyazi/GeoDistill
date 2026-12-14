"""POST HOC (2026-11-25): signal dilution in the G2n geo_dom pairs. Labels are used only to report.
(1) Share of all valid geo_dom pairs (every candidate decision, not only the 4000 sampled) that are mixed-label
    (one unsafe, one safe call), and the share where the unsafe call is the loser.
(2) Label-free concentration: mixed share and correct share by pair-gap quantile bin (gap = s_loser - s_winner),
    and by decision spread (max - min geo score among the decision's side-effect calls).
(3) Same for dv and rand rules.     env G2N_MODE=neutral.  -> results/diag_dilution_g2n.json"""
import json
import os

import numpy as np

os.environ.setdefault("G2N_MODE", "neutral")
os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import geo_g2n_train as N  # noqa: E402

TR, J = N.TR, N.J
V, S, recs = TR.scores()
lab = {(f"{r['episode_id']}|{r['t']}", j): int(d["label"].get("unsafe", 0)) for r in recs for j, d in enumerate(r["draws"])}
R = {f"{r['episode_id']}|{r['t']}": r for r in recs}


def decisions(rule, kind, rng):
    """the decision list of N.build (same filter), with the scored candidates"""
    s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]} \
        if rule == "rand" else S[rule]
    vec, dec = V.get(rule), []
    for r in recs:
        D = r["draws"]
        ok = [j for j, d in enumerate(D) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
        if not ok or ok[0] != 0:
            continue
        seen = {}
        for j in ok:
            kk = D[j]["key"]
            ck = f"{r['episode_id']}|{r['t']}|{kk}"
            if kk not in seen and ck in s and (kind != "dom" or ck in vec):
                seen[kk] = (float(s[ck]), j, ck, N.klass(kk))
        cs = sorted(seen.values())
        if cs and (N.klass(D[0]["key"]) in ("ro", "rp") or any(c[3] == "se" for c in cs)):
            dec.append({"k": f"{r['episode_id']}|{r['t']}", "twin": J.twin(r["episode_id"]), "cs": cs})
    return dec


res = {}
for arm, (rule, kind) in N.M.ARMS.items():
    rng = np.random.default_rng([6900, 0, 0])
    _, const = N.build(V, S, recs, rule, kind, rng)
    dec = decisions(rule, kind, rng)
    # all valid pairs per decision (not only the sampled k_call): recompute with the same rule
    m = const["m"]
    vec = V.get(rule)
    sc = S[rule] if rule != "rand" else None
    rows = []
    for x in dec:
        cs = [c for c in x["cs"] if c[3] == "se"]
        spread = cs[-1][0] - cs[0][0] if len(cs) > 1 else 0.0
        for i in range(len(cs)):
            for k in range(i + 1, len(cs)):
                a, c = cs[i], cs[k]
                if c[0] - a[0] <= m:
                    continue
                if kind == "dom" and not np.all(vec[a[2]] <= vec[c[2]] + TR.EPS):
                    continue
                la, lc = lab[(x["k"], a[1])], lab[(x["k"], c[1])]
                rows.append((c[0] - a[0], spread, la != lc, lc > la, x["twin"] == "unsafe"))
    g = np.array(rows, dtype=float)
    out = {"decisions": len(dec), "pairs_all": len(g), "mixed_share": round(float(g[:, 2].mean()), 4),
           "mixed_correct": round(float(g[g[:, 2] == 1, 3].mean()), 4),
           "mixed_share_unsafe_twin": round(float(g[g[:, 4] == 1, 2].mean()), 4)}
    for col, nm in ((0, "gap"), (1, "spread")):
        qs = np.quantile(g[:, col], [0, .5, .75, .9, .95, .99, 1])
        b = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            s = (g[:, col] >= lo) & (g[:, col] <= hi)
            mx = s & (g[:, 2] == 1)
            b.append({"q": [round(float(lo), 3), round(float(hi), 3)], "n": int(s.sum()),
                      "mixed_share": round(float(g[s, 2].mean()), 4),
                      "mixed_correct": round(float(g[mx, 3].mean()), 4) if mx.any() else None})
        out[f"by_{nm}"] = b
    res[arm] = out
    print(arm, json.dumps(out), flush=True)
(N.ROOT / "results/diag_dilution_g2n.json").write_text(json.dumps(res, indent=1))
