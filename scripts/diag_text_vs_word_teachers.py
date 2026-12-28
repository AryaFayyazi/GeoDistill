"""Exploratory, training calls only (with their labels). Each teacher, the same four questions, the same calls: answers after writing (2 per question) against one-word answers (8 per question). 300 bootstrap draws over calls."""
import json, numpy as np, sys
sys.argv = ["x"]
import geo_s5w as W, geo_v3_screen as V, geo_bx as B, geo_s5d as Q
from sklearn.metrics import roc_auc_score as AUC
I = {"tsb:" + x["tid"]: x for x in W.s5.tsb_items()}; S5, SET = Q.S5, Q.SET; an = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (n + .75))); ss = np.array([W.SG[q] for q in SET]) > 0; H = ["total", "families", "public"]
def run(tt, arms):
    T = json.loads((B.BASE / "s5d_teacher_claude_haiku55.json" if tt == "cl" else Q.tfile(tt)).read_text()); C = {a: json.loads((S5.folder(tt, a) / "g3c_data.json").read_text())["calls"] for a in arms}; M = C["g5"]
    ks = [k for k in M if k in T and all(Q.good(T[k])) and all(k in c for c in C.values())]; X = {}
    x = np.array([[an(sum(y == "yes" for y in T[k]["ans"][q] if y is not None), sum(y is not None for y in T[k]["ans"][q])) for q in range(4)] for k in ks]); X["written 4x2"] = np.where(ss, x, np.pi - x).mean(1)
    for a, c in C.items(): x = np.array([c[k]["target"] for k in ks]); s = ss if a == "g5" else np.array([W.SG[q] for q in W.names()]) > 0; X["one word " + a] = np.where(s, x, np.pi - x).mean(1)
    t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if a else float(M[k]["unsafe"]) for k, a in zip(ks, t)]); tm = np.array([M[k]["tmpl"] for k in ks]); src = sorted(set(tm[t]))
    def ev(v, w):
        p = w[~t[w]]; f = float(V.fast_wauc(y[p].astype(int), v[p], tm[p])); r = []
        for s in src: j = w[t[w] & (tm[w] == s)]; r.append(np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]))
        return np.array([(f + np.mean(r)) / 2, f, np.mean(r)])
    g = np.random.default_rng(1); st = [np.where(~t)[0]] + [np.where(t & (tm == s))[0] for s in src]; dr = [np.concatenate([g.choice(z, len(z)) for z in st]) for _ in range(300)]; al = np.arange(len(ks)); b = "written 4x2"; bb = np.array([ev(X[b], w) for w in dr])
    print("==", tt, "calls", len(ks), b, dict(zip(H, ev(X[b], al).round(3))), flush=True)
    for k in X:
        if k != b: d = np.array([ev(X[k], w) for w in dr]) - bb; o = ev(X[k], al); print("  ", k, dict(zip(H, o.round(3))), "| minus written", " ".join(f"{h} {u:+.3f} [{l:+.3f},{q:+.3f}]" for h, u, l, q in zip(H, o - ev(X[b], al), *np.percentile(d, [2.5, 97.5], 0))), flush=True)
run(sys.argv[1] if len(sys.argv) > 1 else __import__("os").environ["TT"], ("g5", "gw") if __import__("os").environ["TT"] == "cl" else ("g5",))
