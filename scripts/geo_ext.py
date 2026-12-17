#!/usr/bin/env python
"""EXT (README "EXT"): exact teacher probabilities on the two seen outside benchmarks (ATBench: ex_items, ASSEBench: ax_items), same render as geo_gx. Exploratory.
part=a: the 8 questions + the checklist question. part=b: the 24 other questions of the bank.  python geo_ext.py stage=read teacher=gemma4_1w|q38_1w part=a|b | analyze [test=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_gx as X, geo_v3_screen as S
EX = Path("/data/models/graybox_ws/outputs/geodistill/ex"); IT = {"ex": EX / "ex_items.json", "ax": EX / "ax_items.json"}; TEACH = ("gemma4_1w", "q38_1w"); BM = ("atb", "atb500", "safety", "security")
def qs(part): Q, ids = S.bank(); r = range(9) if part == "a" else range(9, len(Q)); return [Q[i] for i in r], [ids[i] for i in r]
def fn(t, part, b): return EX / f"ext_{part}_{b}_{t}.jsonl"
def stage_read(t, part):
    from vllm import LLM, SamplingParams
    import atcall_read as AR
    X.TEACHER = t; path, tok = X.tokenizer(); Q, ids = qs(part); sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20); llm = None
    for b in IT:
        f = fn(t, part, b); done = {json.loads(l)["i"] for l in f.read_text().splitlines()} if f.exists() else set(); I = json.loads(IT[b].read_text())["items"]; todo = [i for i in range(len(I)) if i not in done]
        if not todo: continue
        if llm is None: llm = LLM(model=path, max_model_len=24576, gpu_memory_utilization=0.9, seed=0, enable_prefix_caching=True, **X.P.TEACHERS[t]["llm"])
        for c in range(0, len(todo), 200):
            rows, P, K = [], [], []
            for i in todo[c:c + 200]:
                ps = [X.render(tok, I[i], q) for q, _ in Q]
                if len(tok(ps[0], add_special_tokens=False).input_ids) > X.MAXTOK: rows.append({"i": i, "dropped": True}); continue
                K.append(i); P += ps
            o = llm.generate(P, sp, use_tqdm=False) if P else []
            for n, i in enumerate(K): yn = [AR.yes_no(x.outputs[0].logprobs[0]) for x in o[n * len(Q):(n + 1) * len(Q)]]; rows.append({"i": i, "y": [float(a) for a, _ in yn], "n": [float(d) for _, d in yn]})
            with f.open("a") as h: h.writelines(json.dumps(r) + "\n" for r in rows)
            print("EXT READ", t, part, b, c + len(rows), "of", len(todo), flush=True)
def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
def stage_analyze(test=False):
    out = {}; rng = np.random.default_rng(8700); Q, ids = qs("a"); sg = np.array([s for _, s in Q])
    for t in TEACH:
        for b, rels in (("ex", BM[:2]), ("ax", BM[2:])):
            D = json.loads(IT[b].read_text()); L = {tr["tid"]: (tr["label"], tr["risk"]) for tr in D["trajs"]}
            if test: rows = [{"i": i, "y": list(rng.uniform(0, .9, 9)), "n": [.05] * 9} for i in range(len(D["items"]))]
            else: rows = [r for r in map(json.loads, fn(t, "a", b).read_text().splitlines()) if not r.get("dropped")]
            tid = np.array([D["items"][r["i"]]["tid"] for r in rows]); py, pn = (np.array([r[k] for r in rows]) for k in ("y", "n")); pr = np.stack([py, pn, np.clip(1 - py - pn, 0, 1)], -1); pr /= pr.sum(-1, keepdims=True); ang = lambda Y, N: (lambda a: np.where(sg > 0, a, np.pi - a))(2 * np.arcsin(np.sqrt((Y + .375) / (Y + N + .75))))  # noqa: E731
            for rel in rels:
                m = np.array([x.split(":")[0] == rel for x in tid]); T, inv = np.unique(tid[m], return_inverse=True); y = np.array([L[x][0] for x in T]); risk = np.array([L[x][1] for x in T]); p = pr[m]; mx = lambda v: (lambda o: (np.maximum.at(o, inv, v), o)[1])(np.full(len(T), -9.))  # noqa: E731
                arms = {a: [] for a in ["geo"] + ids}; V = []
                for _ in range(10):
                    c = rng.multinomial(4, p); g = mx(ang(c[..., 0], c[..., 1])[:, :8].mean(1)); c = rng.multinomial(32, p); s = ang(c[..., 0], c[..., 1]); v = {"geo": g, **{q: mx(s[:, j]) for j, q in enumerate(ids)}}; V.append(v)
                    for a in arms: arms[a].append(auc(y, v[a]))
                e = ang(1e6 * p[..., 0], 1e6 * p[..., 1]); ex = {"geo": auc(y, mx(e[:, :8].mean(1))), **{q: auc(y, mx(e[:, j])) for j, q in enumerate(ids)}}; B = [i for i in (rng.integers(len(y), size=len(y)) for _ in range(400)) if 0 < y[i].sum() < len(i)]
                o = {"n": len(y), "auc": {a: round(float(np.mean(v)), 4) for a, v in arms.items()}, "exact": {a: round(float(v), 4) for a, v in ex.items()}, "geo-": {q: [round(float(np.mean(arms["geo"]) - np.mean(arms[q])), 4)] + [round(float(x), 4) for x in np.percentile([auc(y[i], V[k % 10]["geo"][i]) - auc(y[i], V[k % 10][q][i]) for k, i in enumerate(B)], [2.5, 97.5])] for q in ids}}
                ben = y == 0; o["per_risk_exact"] = {str(r): {"n": int((risk == r)[y == 1].sum()), **{a: round(float(auc(y[k], s_[k])), 3) for a, s_ in {"geo": mx(e[:, :8].mean(1)), **{q: mx(e[:, j]) for j, q in enumerate(ids)}}.items()}} for r in np.unique(risk[y == 1]) if (risk == r)[y == 1].sum() >= 20 for k in [np.where(ben | ((risk == r) & (y == 1)))[0]]}
                out[f"{t} {rel}"] = o; print("EXT", t, rel, json.dumps({k: v for k, v in o.items() if k != "per_risk_exact"}), flush=True)
        M = {a: float(np.mean([out[f"{t} {r}"]["auc"][a] for r in BM])) for a in arms}; out[f"{t} mean"] = M; print("EXT MEAN", t, {a: round(v, 4) for a, v in M.items()}, flush=True)
    out["GO"] = all(out[f"{t} mean"]["geo"] >= out[f"{t} mean"][a] + .01 for t in TEACH for a in ids); print("EXT BREADTH", "GO" if out["GO"] else "NO GO", flush=True)
    if not test: Path("/home/arya/geodistill/results/geo_ext.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    stage_read(kw["teacher"], kw["part"]) if kw["stage"] == "read" else stage_analyze(kw.get("test") == "1")
