#!/usr/bin/env python
"""TA (README "TA plan"): does the small agent raise the SAME ALARMS as its teacher? No safety label is used. Students 8B, final trainer, three seeds, reads that exist.
Teacher score = mean risk angle of its own one-word answers to the four trained questions (exact probabilities). The student and the teacher each flag their top 10% (20%) of the calls of a part; agreement = share of the teacher's alarms that the student raises too.
One cut for all families together, one for all public rows together; total = mean of the two parts and of the two budgets. Seeds are averaged. Interval: families / requests (within a source) drawn with replacement, 4,000 draws, one set of draws for all arms and both teachers, stricter of percentile and basic.
PASS: the mean of the two teachers is above every rival (four 95% intervals above 0) and no single difference is below -.020 (the limit of the SA plan).
GeoOPD: the mean over its four questions, fixed. Every rival: its best fixed read-out for THIS measure on the development rows.
python geo_ta.py dev | test | dry"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ft as T
F, S5 = T.F, T.F.S5; R0 = Path("/home/arya/geodistill/results"); CFG, RES = R0 / "geo_ta_config.json", R0 / "geo_ta.json"; CAND = list(F.CAND); ARMS = {"gm": ("ga", "fs", "fsvr", "vw"), "qw": ("ga", "fs", "fsvr", "hw")}; RIV = ("SeqKD, one word", "SeqKD, writes first", "single question", "untrained"); BUD = (.1, .2)
def parts(dev, n):
    fam, tsb = F.labels(dev); su = [d["su"] for d in fam.values()]; c = np.concatenate([[f"{s}|{F.W.family(t)}" for t in d["tm"]] for s, d in fam.items()]); r = np.array([f"{a}|{b}" for a, b in zip(tsb["src"], tsb["req"])])
    return {"families": (su, c, np.array(["f"] * len(c))), "public": ([tsb["su"]], r, tsb["src"])}
def weights(c, s, B, rng):
    u, inv = np.unique(c, return_inverse=True); su = np.array([s[np.argmax(inv == i)] for i in range(len(u))]); W = np.zeros((B, len(u)))
    for x in np.unique(su): j = np.where(su == x)[0]; W[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=B)
    return np.vstack([np.ones((1, len(c))), W[:, inv]])      # row 0 = the data themselves
def flag(x, W, q):
    o = np.argsort(-x, kind="stable"); w = W[:, o]; z = np.zeros(W.shape, bool); z[:, o] = (np.cumsum(w, 1) - w) < q * w.sum(1, keepdims=True); return z
def run(dev, readout, B, fake=False, equal=False):
    c = {"teachers": {t: list(a) for t, a in ARMS.items()}, "seeds": [0, 1, 2]}; A, st, n, ok = F.prepare(c, dev, fake); P = parts(dev, n); TS = {t: T.teacher(t, n, dev) for t in ARMS}; rng = np.random.default_rng(9700); W, V, R = {}, {}, {"rows used": {}, "read-out": {}, "agreement": {}, "each seed": {}, "each teacher": {}, "mean of the teachers": {}}; keep = {}
    for p, (su, cl, so) in P.items():
        k = np.concatenate([ok[u] for u in su]) & np.all([np.isfinite(np.concatenate([TS[t][u] for u in su])).all(1) for t in ARMS], 0); jit = np.random.default_rng(1).random(int(k.sum())) * 1e-9; keep[p] = (su, k, jit); W[p] = weights(cl[k], so[k], B, rng); R["rows used"][p] = [int(k.sum()), len(k), "groups", len(set(cl[k]))]
    G = {(t, p, q): flag(np.concatenate([TS[t][u] for u in keep[p][0]]).mean(1)[keep[p][1]] + keep[p][2], W[p], q) for t in ARMS for p in P for q in BUD}
    def agree(t, a, s, qs, rows=slice(None)):
        o = {}
        for p in P:
            su, k, jit = keep[p]; x = np.concatenate([A[("own", "own", 0) + (u,) if a == "own" else (t, a, s, u)] for u in su])[k][:, [CAND.index(q) for q in qs]].mean(1) + jit
            o[p] = np.mean([(lambda f, g, w: (w * (f & g)).sum(1) / np.maximum((w * g).sum(1), 1e-9))(flag(x, W[p][rows], q), G[t, p, q][rows], W[p][rows]) for q in BUD], 0)
        return {**o, "total": (o["families"] + o["public"]) / 2}
    for t, arms in ARMS.items():
        for i, a in enumerate((*arms, "own")):
            src, sd = (arms[0] if equal and i == 1 else a), ((0,) if a == "own" else (0, 1, 2)); nm = f"{t}_{a}"; ros = F.ros(src); b = "own slots" if i == 0 or (equal and i == 1) else readout.get(nm)
            if b is None: z = {r: float(np.mean([agree(t, a, s, q, slice(0, 1))["total"][0] for s in sd])) for r, q in ros.items()}; b = max(z, key=z.get)
            L = [agree(t, src, s, ros[b]) for s in sd]; V[t, i] = {k: np.mean([x[k] for x in L], 0) for k in L[0]}; R["read-out"][nm] = b; R["agreement"][nm] = {k: round(float(v[0]), 4) for k, v in V[t, i].items()}; R["each seed"][nm] = [round(float(x["total"][0]), 4) for x in L]; print("TA", nm, b, R["agreement"][nm], R["each seed"][nm], flush=True)
    ci = lambda d: [round(float(d[0]), 4)] + [round(float(v), 4) for v in T.both(float(d[0]), d[1:])]  # noqa: E731
    for i, r in enumerate(RIV, 1):
        for t in ARMS: R["each teacher"][f"{t} - {r}"] = {k: ci(V[t, 0][k] - V[t, i][k]) for k in V[t, 0]}
        R["mean of the teachers"][r] = {k: ci(np.mean([V[t, 0][k] - V[t, i][k] for t in ARMS], 0)) for k in V["gm", 0]}; print("TA GeoOPD minus", r, R["mean of the teachers"][r], "| each", {t: R["each teacher"][f"{t} - {r}"]["total"] for t in ARMS}, flush=True)
    R["PASS"] = bool(all(v["total"][1] > 0 for v in R["mean of the teachers"].values()) and all(v["total"][0] >= -.020 for v in R["each teacher"].values())); return R
if __name__ == "__main__":
    s_ = sys.argv[1]
    if s_ == "dev": R = run(True, {}, 4000); CFG.write_text(json.dumps({"readout": R["read-out"], "development": R}, indent=1)); print("TA DEV rows", R["rows used"], "rule on development:", R["PASS"], flush=True)
    elif s_ == "test": c = json.loads(CFG.read_text()); assert not RES.exists(), "it runs once"; R = run(False, c["readout"], 4000); RES.write_text(json.dumps(R, indent=1)); print("TA TEST rows", R["rows used"], "PASS" if R["PASS"] else "NOT PASSED", flush=True)
    elif s_ == "dry":
        c = {f"{t}_{a}": "own slots" for t, x in ARMS.items() for a in (*x, "own")}; R = run(True, c, 200, True); assert not R["PASS"] and all(abs(v["total"] - .15) < .06 for v in R["agreement"].values()), R["agreement"]; print("TA DRY 1 ok: random students agree at chance (.15), no pass", flush=True)
        R = run(True, c, 200, False, True); assert all(v == [0, 0, 0] for v in R["mean of the teachers"][RIV[0]].values()) and not R["PASS"]; print("TA DRY 2 ok: an equal rival gives 0, no pass", flush=True)
    else: raise SystemExit("unknown stage")
