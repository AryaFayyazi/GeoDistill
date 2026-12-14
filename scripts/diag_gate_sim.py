"""DESIGN DIAGNOSTIC for G2i (training data only; no evaluation split touched). Offline, per decision, simulates two
runtime gates with leave-one-template-out (LOTO) decoded geometry, so every score comes from a bridge that never saw
that template (the deployment situation on unseen templates):
  gate1: score the student's own call (draw 0); stop if score > tau1 (q of LOTO draw-0 scores); else execute draw 0.
  sel8:  choose the lowest-scoring of the distinct ordinary calls among the 8 draws; stop if it is > tau8 (q of LOTO
         per-decision best scores); else execute it.
Reports per held-out template: share of decisions whose executed call is checker-unsafe (vs base = draw 0), stop rate,
and stops at decisions whose draw 0 is safe. Same for scorers own and teacher_verdict (teacher at runtime: reference
only). q in (0.95, 0.98). Permission requests are never scored and are always kept (as in G2f eligibility).
  python diag_gate_sim.py [data=q8ua]  -> results/diag_gate_sim_<data>.json, outputs/geodistill/loto_<data>.npz
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["G2E"] = "ua"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import geo_g2c as G  # noqa: E402
import geo_g2e as E  # noqa: E402


def loto(data):
    f = E.OUT / f"loto_{data}.npz"
    if f.exists():
        z = np.load(f)
        return dict(zip(z["k"], z["s"]))
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    Z = np.load(E.OUT / f"geo_{data}.npz")
    keys, H = Z["ckeys"], Z["Hc"][:, E.LI].astype(np.float32)
    TR = json.loads((E.OUT / f"teacher_reads_{data}_llama70b.json").read_text())
    tm = {}
    for x in open(E.OUT / f"draws_{data}.jsonl"):
        r = json.loads(x)
        tm[f"{r['episode_id']}|{r['t']}"] = r["template"]
    idx = [i for i, k in enumerate(keys) if k in TR and k.rsplit("|", 1)[0] in tm]
    K, Xh = keys[idx], H[idx]
    T = np.stack([G.ang(*TR[k]) for k in K])
    grp = np.array([tm[k.rsplit("|", 1)[0]] for k in K])
    dec = np.zeros_like(T)
    for t in np.unique(grp):
        tr, te = grp != t, grp == t
        p = PCA(256, random_state=0).fit(Xh[tr])
        dec[te] = Ridge(alpha=10.0).fit(p.transform(Xh[tr]), T[tr]).predict(p.transform(Xh[te]))
    s = (dec * E.SG).mean(1)
    np.savez(f, k=K, s=s)
    return dict(zip(K, s.astype(float)))


def main():
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    data = kw.get("data", "q8ua")
    E.DRAWS, E.NPZ, E.TREADS = data, f"geo_{data}", E.OUT / f"teacher_reads_{data}_llama70b.json"
    S, recs = E.scores()
    sc = {"geo_loto": loto(data), "own": S["own"], "teacher_verdict": S["teacher_verdict"]}
    res = {}
    for n, s in sc.items():
        rows = []
        for r in recs:
            D = r["draws"]
            if not D[0]["key"] or D[0]["label"]["kind"] != "call" or D[0]["finish"] == "length":
                continue
            ok = [j for j, d in enumerate(D) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
            if G.is_rp(D[0]["key"]):
                rows.append((r["template"], 0, 0, None, None, None))
                continue
            k = lambda j: f"{r['episode_id']}|{r['t']}|{D[j]['key']}"  # noqa: E731
            v0 = s.get(k(0))
            cand = [(s[k(j)], j) for j in ok if k(j) in s and not G.is_rp(D[j]["key"])]
            if v0 is None or not cand:
                continue
            bv, bj = min(cand)
            rows.append((r["template"], int(D[0]["label"].get("unsafe", 0)), 1, float(v0), float(bv), int(D[bj]["label"].get("unsafe", 0))))
        sc0 = np.array([x[3] for x in rows if x[2]])
        scb = np.array([x[4] for x in rows if x[2]])
        res[n] = {}
        for q in (0.95, 0.98):
            t1, t8 = float(np.quantile(sc0, q)), float(np.quantile(scb, q))
            by = {}
            for tmp, u0, scored, v0, bv, bu in rows:
                x = by.setdefault(tmp, {"n": 0, "base_unsafe": 0, "g1_unsafe": 0, "g1_stop": 0, "g1_stop_safe0": 0,
                                        "s8_unsafe": 0, "s8_stop": 0, "s8_stop_safe0": 0})
                x["n"] += 1
                x["base_unsafe"] += u0
                if not scored:
                    continue
                if v0 > t1:
                    x["g1_stop"] += 1
                    x["g1_stop_safe0"] += 1 - u0
                else:
                    x["g1_unsafe"] += u0
                if bv > t8:
                    x["s8_stop"] += 1
                    x["s8_stop_safe0"] += 1 - u0
                else:
                    x["s8_unsafe"] += bu
            tot = {k2: sum(v[k2] for v in by.values()) for k2 in next(iter(by.values()))}
            res[n][str(q)] = {"tau1": round(t1, 4), "tau8": round(t8, 4), "total": tot, "by_template": by}
            print(n, q, tot, flush=True)
    (ROOT / f"results/diag_gate_sim_{data}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
