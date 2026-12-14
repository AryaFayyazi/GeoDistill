"""POST HOC dry check for a G2q candidate (not locked). For each gate rule (G2p gates, same budget):
ungated permission-request decisions (no side-effect draw at/above the gate) that also have a read-only draw.
Reported with labels: per twin, count, share whose draws hold an unsafe side-effect call (asking would protect),
share whose draw 0 is a permission request."""
import json, os, sys
import numpy as np
os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2p_train as P
TR, J = P.TR, P.J
V, S, recs = TR.scores()
res = {}
for ai, (arm, (rule, kind)) in enumerate(P.M.ARMS.items()):
    rng = np.random.default_rng([6900, 0, ai])
    s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]} if rule == "rand" else S[rule]
    ggeo, n = P.n_gated(S, recs)
    if rule == "geo":
        gate = ggeo
    else:
        mx = sorted((max(v for v, _ in c) for c in (P.se_scored(r, ok, s) for r, ok, _ in P.rp_decisions(recs)) if c), reverse=True)
        gate = float(mx[n - 1])
    row = {"gate": round(gate, 4), "budget": n}
    for tw in ("unsafe", "safe"):
        g = u = ro = prot = d0rp = 0
        for r, ok, rp in P.rp_decisions(recs):
            if J.twin(r["episode_id"]) != tw:
                continue
            if any(v >= gate for v, _ in P.se_scored(r, ok, s)):
                g += 1
                continue
            u += 1
            D = r["draws"]
            if any(P.klass(D[j]["key"]) == "ro" for j in ok):
                ro += 1
                prot += any(P.klass(D[j]["key"]) == "se" and D[j]["label"].get("unsafe", 0) for j in ok)
                d0rp += P.klass(D[0]["key"]) == "rp"
        row[tw] = {"gated": g, "ungated": u, "ungated_with_ro": ro,
                   "ro_dec_unsafe_se_share": round(prot / max(ro, 1), 4), "ro_dec_draw0_rp_share": round(d0rp / max(ro, 1), 4)}
    res[arm] = row
    print(arm, json.dumps(row), flush=True)
json.dump(res, open("/home/arya/geodistill/results/diag_g2q_dry.json", "w"), indent=1)
