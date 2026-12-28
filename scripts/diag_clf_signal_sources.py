"""Exploratory, training calls only (with their labels). Claude Haiku 5.5: quality of its one-word answers and of its answers after writing, by source, and of both together. 1,000 bootstrap draws over calls."""
import json, numpy as np, sys
sys.argv = ["x"]
import geo_s5w as W, geo_v3_screen as V, geo_bx as B, geo_s5d as Q
from sklearn.metrics import roc_auc_score as AUC
I = {"tsb:" + x["tid"]: x for x in W.s5.tsb_items()}; S5, SET = Q.S5, Q.SET; an = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (n + .75)))
C = {a: json.loads((S5.folder("cl", a) / "g3c_data.json").read_text())["calls"] for a in ("gw", "g5")}; T = json.loads((B.BASE / "s5d_teacher_claude_haiku55.json").read_text())
ks = [k for k in C["gw"] if k in T and all(Q.good(T[k])) and k in C["g5"]]; M = C["gw"]; nm = W.names(); sg = np.array([W.SG[q] for q in nm]) > 0; ss = np.array([W.SG[q] for q in SET]) > 0
tx = np.array([[an(sum(y == "yes" for y in T[k]["ans"][q] if y is not None), sum(y is not None for y in T[k]["ans"][q])) for q in range(4)] for k in ks]); tx = np.where(ss, tx, np.pi - tx)
w2 = np.array([C["gw"][k]["target"] for k in ks]); w2 = np.where(sg, w2, np.pi - w2); g5 = np.array([C["g5"][k]["target"] for k in ks]); g5 = np.where(ss, g5, np.pi - g5)
X = {"written, 4 q x 2": tx.mean(1), "one word, same 4 q x 8": g5.mean(1), "one word, 10 q": w2.mean(1), "written + one word 10 q": (tx.mean(1) + w2.mean(1)) / 2, "written + one word 4 q": (tx.mean(1) + g5.mean(1)) / 2}
t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if a else float(M[k]["unsafe"]) for k, a in zip(ks, t)]); tm = np.array([M[k]["tmpl"] for k in ks]); src = sorted(set(tm[t])); print("calls", len(ks), "family", int((~t).sum()), "unsafe", int(y[~t].sum()), {s: int((t & (tm == s)).sum()) for s in src}, flush=True)
def ev(v, w):
    p = w[~t[w]]; r = [float(V.fast_wauc(y[p].astype(int), v[p], tm[p]))]
    for s in src: j = w[t[w] & (tm[w] == s)]; r.append(np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]))
    return np.array([(r[0] + np.mean(r[1:])) / 2, r[0], np.mean(r[1:]), *r[1:]])
g = np.random.default_rng(1); al = np.arange(len(ks)); st = [np.where(~t)[0]] + [np.where(t & (tm == s))[0] for s in src]; dr = [np.concatenate([g.choice(z, len(z)) for z in st]) for _ in range(300)]
H = ["total", "families", "public", *src]; O = {k: ev(v, al) for k, v in X.items()}; BS = {k: np.array([ev(v, w) for w in dr]) for k, v in X.items()}; b = "written, 4 q x 2"
for k in X: print(f"{k:26s}", " ".join(f"{h}={a:.3f}" for h, a in zip(H, O[k])))
for k in X:
    if k != b: print(f"{k:26s} minus written:", " ".join(f"{h} {o:+.3f} [{lo:+.3f},{hi:+.3f}]" for h, o, lo, hi in zip(H, O[k] - O[b], *np.percentile(BS[k] - BS[b], [2.5, 97.5], 0))))
