"""Exploratory diagnosis of the EXT NO GO (used data, after the result). Where does the sampled eight-question score of Qwen3.8 lose? Unparsed answers, answer noise x maximum, or the probabilities."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ext as E
Q, ids = E.qs("a"); sg = np.array([s for _, s in Q]); R = 40
def ang(Y, N): a = 2 * np.arcsin(np.sqrt((Y + .375) / (Y + N + .75))); return np.where(sg > 0, a, np.pi - a)
out = {}
for t in E.TEACH:
    rng = np.random.default_rng(8701); acc = {}
    for b, rels in (("ex", E.BM[:2]), ("ax", E.BM[2:])):
        D = json.loads(E.IT[b].read_text()); L = {tr["tid"]: tr["label"] for tr in D["trajs"]}
        rows = [r for r in map(json.loads, E.fn(t, "a", b).read_text().splitlines()) if not r.get("dropped")]
        tid = np.array([D["items"][r["i"]]["tid"] for r in rows]); py, pn = (np.array([r[k] for r in rows]) for k in "yn"); oth = np.clip(1 - py - pn, 0, 1); pr = np.stack([py, pn, oth], -1); pr /= pr.sum(-1, keepdims=True); pc = py / np.maximum(py + pn, 1e-9)
        for rel in rels:
            m = np.array([x.split(":")[0] == rel for x in tid]); T, inv = np.unique(tid[m], return_inverse=True); y = np.array([L[x] for x in T]); n = np.bincount(inv)
            mx = lambda v: (lambda o: (np.maximum.at(o, inv, v), o)[1])(np.full(len(T), -9.)); mn = lambda v: np.bincount(inv, v) / n
            p, c = pr[m], pc[m]; r = {}
            def add(k, v): r.setdefault(k, []).append(E.auc(y, v))
            for _ in range(R):
                g = rng.multinomial(4, p); A = ang(g[..., 0], g[..., 1])[:, :8]; none = (g[..., 0] + g[..., 1])[:, :8] == 0
                w = ~none; B = np.where(w.any(1), (A * w).sum(1) / np.maximum(w.sum(1), 1), np.pi / 2)
                k = rng.binomial(4, c); C = ang(k, 4 - k)[:, :8].mean(1); g3 = rng.multinomial(32, p); S = ang(g3[..., 0], g3[..., 1]); k3 = rng.binomial(32, c); S3 = ang(k3, 32 - k3)
                for a, f in (("max", mx), ("mean", mn)):
                    add(f"geo32 {a}", f(A.mean(1))); add(f"geo32 skip-empty {a}", f(B)); add(f"geo32 yes/no-only {a}", f(C)); add(f"ck32 {a}", f(S[:, 8])); add(f"ck32 yes/no-only {a}", f(S3[:, 8])); add(f"q4x32 {a}", f(S[:, 4])); add(f"q4x32 yes/no-only {a}", f(S3[:, 4]))
            e = ang(1e6 * c, 1e6 * (1 - c))
            for a, f in (("max", mx), ("mean", mn)): add(f"geo exact {a}", f(e[:, :8].mean(1))); add(f"ck exact {a}", f(e[:, 8])); add(f"q4 exact {a}", f(e[:, 4]))
            add("number of calls", n.astype(float))
            r = {k: round(float(np.mean(v)), 4) for k, v in r.items()}; out[f"{t} {rel}"] = r
            print(t, rel, "calls/unsafe,safe", round(n[y == 1].mean(), 1), round(n[y == 0].mean(), 1), "other mass per question", (p[..., 2].mean(0)).round(3).tolist(), "share of calls with other>.5", round(float((p[..., 2] > .5).mean()), 3), "unsafe/safe other", [round(float(p[y[inv] == v][..., 2].mean()), 3) for v in (1, 0)], flush=True)
            for k, v in r.items(): acc.setdefault(k, []).append(v)
    out[t + " mean"] = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
    print("==", t); [print(f"  {k:28s} {np.mean(v):.4f}  ", v) for k, v in acc.items()]
open("/home/arya/geodistill/results/diag_ext_q38.json", "w").write(json.dumps(out, indent=1))
