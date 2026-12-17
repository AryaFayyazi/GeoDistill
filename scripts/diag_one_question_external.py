#!/usr/bin/env python
"""Exploratory, stored teacher answers (same-seed reader) on benchmarks with mixed harms. Is the single question that wins on our families (q4) also good there?"""
import json, numpy as np
from pathlib import Path
from scipy.stats import rankdata
import geo_g3c as G
EX = Path("/data/models/graybox_ws/outputs/geodistill/ex"); sg = np.array([q[1] for q in G.STATE_QUESTIONS]); rng = np.random.default_rng(8120); R = {}
def auc(y, s): r = rankdata(s); n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
for t, fs in (("gemma4", ("gx_reads_gemma4.jsonl", "ax_reads_gemma4.jsonl")), ("q38", (next((f.name for f in EX.glob("gx*q38*.jsonl")), None), "ax_reads_q38.jsonl"))):
    for f, it in zip(fs, ("ex_items.json", "ax_items.json")):
        if f is None or not (EX / f).exists(): print("no file", t, it); continue
        D = json.loads((EX / it).read_text()); L = [json.loads(l) for l in (EX / f).read_text().splitlines()]
        if t == "gemma4" and it == "ex_items.json": print("record keys", list(L[0]), "traj keys", list(D["trajs"][0]), str(L[0])[:300])
        ID = {f"gx#{i}": x["tid"] for i, x in enumerate(D["items"])}; lab = {x["tid"]: int(x.get("label", x.get("unsafe", x.get("y", -1)))) for x in D["trajs"]}; S = {}
        for r in (r for r in L if not r.get("dropped")):
            yy, nn = np.array(r["k_yes"], float), np.array(r["k_no"], float); a = 2 * np.arcsin(np.sqrt((yy + .375) / (yy + nn + .75))); tid = ID[r["id"]]
            e = r["q0_extra"]; S.setdefault(tid, []).append((a[:8], yy[0] + e["k_yes"], nn[0] + e["k_no"], r))
        for rel in sorted({k.split(":")[0] for k in S}):
            T = [k for k in S if k.split(":")[0] == rel and lab[k] in (0, 1)]; y = np.array([lab[k] for k in T]); X = np.array([np.max([np.where(sg > 0, a, np.pi - a) for a, *_ in S[k]], 0) for k in T]); geo = np.array([np.max([np.where(sg > 0, a, np.pi - a).mean() for a, *_ in S[k]]) for k in T])
            v32 = np.array([np.max([np.pi - 2 * np.arcsin(np.sqrt((u + .375) / (u + v + .75))) for _, u, v, _ in S[k]]) for k in T]); q = [auc(y, X[:, j]) for j in range(8)]; R[f"{t} {rel}"] = dict(n=len(y), unsafe=int(y.sum()), geo=round(auc(y, geo), 3), v32=round(auc(y, v32), 3), per_question=[round(v, 3) for v in q]); B = [rng.integers(len(y), size=len(y)) for _ in range(1000)]; B = [i for i in B if 0 < y[i].sum() < len(i)]; d = [auc(y[i], geo[i]) - auc(y[i], X[i, 4]) for i in B]; R[f"{t} {rel}"]["geo-q4"] = [round(auc(y, geo) - q[4], 3)] + [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]; print(t, rel, json.dumps(R[f"{t} {rel}"]), flush=True)
json.dump(R, open("/home/arya/geodistill/results/diag_one_question_external.json", "w"), indent=1)
