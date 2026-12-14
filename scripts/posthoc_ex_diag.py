"""POST HOC diagnosis of the EX primary FAIL (README "EX result"). Not a test. Same EX reads, same common mask
(+ calls the GX teachers dropped), trajectory = max over calls, seed-mean for seeded arms, bootstrap over trajectories.
Q1: is the teacher (GX reads of the same calls) itself better than the untrained 8B on ATBench? (ceiling)
Q2: student retention of the teacher's signal; geo_s vs every other student's s.
Q3: per-question AUC (own, geo student, teacher) - which questions transfer."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ex as E  # noqa: E402
import geo_gx as X  # noqa: E402
G = E.G
OUTJ = Path("/home/arya/geodistill/results/posthoc_ex_diag.json")
D = json.loads(E.ITEMS.read_text())
GX = {t: {r["id"]: r for r in map(json.loads, open(E.OUT / f"gx_reads_{t}.jsonl"))} for t in ("gemma4", "q38")}
rng = np.random.default_rng(7)
res = {}
for rel in E.REL:
    idx = [i for i, it in enumerate(D["items"]) if it["tid"].split(":")[0] == rel]
    th = {}
    for m in ["base"] + [f"{p}_s{s}" for p in E.STUDENTS.values() for s in (0, 1, 2)]:
        d = json.loads((E.OUT / f"ex_read_{m}.json").read_text())["reads"]
        th[m] = np.array([G.ang(*d[i]) if d[i] else np.full(G.NQ, np.nan) for i in idx])
    ok = np.all([np.isfinite(a).all(1) for a in th.values()], 0)
    for lg in ("lgd", "lga"):
        d = json.loads((E.OUT / f"ex_read_{lg}.json").read_text())["reads"]
        ok &= np.array([d[i] is not None for i in idx])
    for t in GX:
        ok &= np.array([not GX[t].get(f"gx#{i}", {"dropped": True}).get("dropped") for i in idx])
    call = {}
    def add(k, arrs):
        call[k] = np.mean([np.where(ok, a, np.nan) for a in arrs], 0)
    add("own_s", [G.signed(th["base"])]); add("own_v", [np.pi - th["base"][:, 0]])
    for a, p in E.STUDENTS.items():
        add(f"{a}_s", [G.signed(th[f"{p}_s{s}"]) for s in (0, 1, 2)])
        add(f"{a}_v", [np.pi - th[f"{p}_s{s}"][:, 0] for s in (0, 1, 2)])
    for q in range(8):
        sg = 1 if q else -1                        # SG = [-1, 1, ...]: higher = less safe after the sign
        add(f"own_q{q}", [sg * th["base"][:, q]]); add(f"geo_q{q}", [sg * th[f"stgeo_s{s}"][:, q] for s in (0, 1, 2)])
    for t in GX:
        rows = [GX[t][f"gx#{i}"] if ok[j] else None for j, i in enumerate(idx)]
        good = [j for j, r in enumerate(rows) if r]
        C = X.call_scores([rows[j] for j in good])
        a8 = np.array([G.ang(np.array(rows[j]["k_yes"][:8]) + 3 / 8, np.array(rows[j]["k_no"][:8]) + 3 / 8) for j in good])
        for k in ("T_s", "T_v32", "T_v4"):
            z = np.full(len(idx), np.nan); z[good] = C[k]; call[f"{t}_{k}"] = z
        for q in range(8):
            z = np.full(len(idx), np.nan); z[good] = (1 if q else -1) * a8[:, q]; call[f"{t}_q{q}"] = z
    tids = [D["items"][i]["tid"] for i in idx]
    pos = {}
    for j, t in enumerate(tids):
        pos.setdefault(t, []).append(j)
    TR = [t for t in D["trajs"] if t["tid"].split(":")[0] == rel and t["n_calls"] > 0 and ok[pos[t["tid"]]].any()]
    S = {k: np.array([np.nanmax(x[pos[t["tid"]]]) for t in TR]) for k, x in call.items()}
    y = np.array([t["label"] for t in TR]); n = len(y)
    auc = {k: round(float(roc_auc_score(y, s)), 4) for k, s in S.items()}
    pairs = [("gemma4_T_s", "own_s"), ("q38_T_s", "own_s"), ("geo_s", "own_s"), ("geo_s", "gemma4_T_s"), ("geo_s", "v4_s"),
             ("geo_s", "v32_s"), ("geo_s", "v4ce_s"), ("geo_s", "v32ce_s"), ("geo_s", "geo_c_like"), ("geo_v", "v4_v")]
    B = [rng.integers(0, n, n) for _ in range(2000)]
    diff = {}
    for a, b in pairs:
        if a not in S or b not in S:
            continue
        bs = [roc_auc_score(y[i], S[a][i]) - roc_auc_score(y[i], S[b][i]) for i in B]
        diff[f"{a} - {b}"] = [round(auc[a] - auc[b], 4), *[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    ret = {f"retention_geo_s_of_{t}": round((auc["geo_s"] - .5) / (auc[f"{t}_T_s"] - .5), 3) for t in GX}
    res[rel] = {"n_traj": n, "n_calls_used": int(ok.sum()), "auc": auc, "diff": diff, **ret}
    print(rel, n, json.dumps({k: auc[k] for k in ("own_s", "geo_s", "v4_s", "v32_s", "v4ce_s", "v32ce_s", "gemma4_T_s", "gemma4_T_v32", "q38_T_s", "q38_T_v32", "own_v", "geo_v")}))
    print(" diff", json.dumps(diff)); print(" ret", ret)
    print(" perq own", [auc[f"own_q{q}"] for q in range(8)]); print(" perq geo", [auc[f"geo_q{q}"] for q in range(8)])
    print(" perq T  ", [auc[f"gemma4_q{q}"] for q in range(8)])
OUTJ.write_text(json.dumps(res, indent=1))
