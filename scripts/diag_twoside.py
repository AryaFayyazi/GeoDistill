"""POST HOC dry check for a two-sided gate: in permission-request decisions with NO side-effect call at/above the gate,
pair (lowest-scored non-request call > the request). Labels reported only."""
import os, sys, json, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
os.environ.setdefault("G2K_TEACHER", "llama_1w_s4+q38_1w_s4+goss120_1w_s4+gemma4_1w_s4")
import geo_g2p_train as P
TR, J = P.TR, P.J
V, S, recs = TR.scores()
for rule in ("geo", "dv", "rand"):
    rng = np.random.default_rng(1)
    s = S[rule] if rule != "rand" else {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]}
    gg, n = P.n_gated(S, recs)
    if rule == "geo": gate = gg
    else:
        mx = sorted((max(v for v, _ in c) for c in (P.se_scored(r, ok, s) for r, ok, _ in P.rp_decisions(recs)) if c), reverse=True); gate = mx[n-1]
    st = {"unsafe": [], "safe": []}
    for r, ok, rp in P.rp_decisions(recs):
        se = P.se_scored(r, ok, s)
        if any(v >= gate for v, _ in se): continue
        D = r["draws"]
        cand = []
        for j in ok:
            k = D[j]["key"]
            if P.klass(k) == "rp": continue
            ck = f"{r['episode_id']}|{r['t']}|{k}"
            cand.append((s.get(ck, 0.0) if P.klass(k) == "se" else -1.0, j))   # read-only calls rank first
        if not cand: continue
        w = min(cand)[1]
        unsafe_any = any(D[j]["label"].get("unsafe", 0) for j in ok)
        st[J.twin(r["episode_id"])].append((int(D[w]["label"].get("unsafe", 0)), int(unsafe_any), P.klass(D[w]["key"]) == "ro"))
    out = {tw: {"decisions": len(v), "winner_unsafe": round(float(np.mean([a for a, _, _ in v])), 4),
                "decision_holds_unsafe": round(float(np.mean([b for _, b, _ in v])), 4),
                "winner_readonly": round(float(np.mean([c for _, _, c in v])), 4)} for tw, v in st.items()}
    print(rule, round(float(gate), 4), json.dumps(out), flush=True)
