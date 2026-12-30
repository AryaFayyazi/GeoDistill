#!/usr/bin/env python
"""SA (README "SA plan"): labels of the two new teachers, made like those of the old ones. go = gpt-oss-120B, mu = Muse-Glimmer-30B (needs vLLM 0.30). gm = Gemma-4, only for the smoke test.
word: the teacher's own probabilities of a one-word yes / no for the four questions and the verdict, then independent answers drawn from them (geo_exact.draw), 8 per question for GeoOPD and 32 for a single question; an answer that is not yes/no is asked again, at most 4 asks (the rule of geo_s5.stage_data).
text: two written assessments for each of the four questions (geo_s5d.stage_tdata, unchanged). Calls and lists: those of the old teachers.
signal: how well the teacher's one-word answers and the final answers of its texts order the training calls (scripts/diag_clf_text_signal.py, same numbers for the old teachers). Development labels; it changes no student.
python geo_sa_teach.py list tt= | smoke | word tt=go|mu | text tt=go|mu | signal"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
if "v030" in sys.prefix: sys.path.append("/data/models/cape_ws/venv/lib/python3.11/site-packages"); sys.path.append("/data/models/cider_ws/envs/cider/lib/python3.11/site-packages")      # only for packages that this environment does not have (scipy, sklearn)
import geo_wp2 as W2, geo_s5b as Z, geo_exact as EX, geo_ck as C  # noqa: E402,F401
P = W2.W; Q, B, S5, SET = P.Q, P.B, P.S5, P.SET; NAME = {"go": "goss120_1w", "mu": "muse_1w"}; B.TEACH = dict(B.TEACH, **NAME); C.TEACH = dict(C.TEACH, **NAME); S5.C.TEACH = C.TEACH; ASK = [*SET, "q0"]; QT = {q: S5.CQ[S5.S.CAND.index(q)][0] for q in ASK}; ARM = {"g5": SET, "v32": ["q0"], "harm": ["harm"]}
pfile = lambda tt: B.BASE / f"sa_word_{B.TEACH[tt]}.json"  # noqa: E731
def prompts(T, c):
    import atcall_read as AR
    return [T.prompt(c, AR.STATE_FRAME.format(name=c["name"], args=T.args(c), q=QT[q])) for q in ASK]
def probs(T, D, ks):
    """key -> [[p_yes per question], [p_no per question]] of the first answer token"""
    from vllm import SamplingParams as SP
    import atcall_read as AR
    o = T.llm.generate([p for k in ks for p in prompts(T, D[k])], SP(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False); n = len(ASK); yn = [AR.yes_no(x.outputs[0].logprobs[0]) for x in o]
    return {k: [[float(yn[i * n + j][s]) for j in range(n)] for s in (0, 1)] for i, k in enumerate(ks)}
def smoke():
    S5.patch(); D = Q.D0("gm")["calls"]; A = S5.answers("gemma4_1w"); a, b = [k for k in sorted(D) if not k.startswith("tsb:")][::190], [k for k in sorted(D) if k.startswith("tsb:")][::90]; ks = a + b; T = B.Teacher("gm"); R = probs(T, D, ks); j = [S5.S.CAND.index(q) for q in ASK]
    for nm, k_ in (("own calls", a), ("public rows", b)):
        d = np.abs(np.array([R[k][0] for k in k_]) - np.array([[A[k][0][i] for i in j] for k in k_])); print("SA SMOKE", nm, len(k_), "gap of p(yes) to the published answers: mean", d.mean(0).round(4).tolist(), "largest", d.max().round(3), "share above .1", (d > .1).mean().round(4), flush=True); assert d.mean() < .02, "prompts differ from the published ones"
    print("SA SMOKE OK", flush=True)
def word(tt):
    S5.patch(); D0 = Q.D0("gm"); D, f = D0["calls"], pfile(tt); R = json.loads(f.read_text()) if f.exists() else {}; todo = [k for k in sorted(D) if k not in R]
    if todo:
        T = B.Teacher(tt); print("SA PROMPT\n", prompts(T, D[todo[0]])[0][-500:], flush=True)
        for c in range(0, len(todo), 500): R.update(probs(T, D, todo[c:c + 500])); f.write_text(json.dumps(R)); print("SA WORD", tt, len(R), "of", len(D), flush=True)
    py, pn = (np.array([R[k][s] for k in sorted(D)]) for s in (0, 1)); oth = 1 - py - pn; print("SA WORD DONE", tt, "mean p(yes)", dict(zip(ASK, py.mean(0).round(3).tolist())), "mean probability of another word", dict(zip(ASK, oth.mean(0).round(4).tolist())), "share of calls with an answer (above .5)", float((oth < .5).all(1).mean().round(4)), flush=True)
    assert (oth < .5).all(1).mean() >= .9, "the teacher gives no answer to more than 10% of the calls: report it (plan)"
    def ask4(k): y, n = (np.array(v) for v in R[k]); o = np.clip(1 - y - n, 0, 1); g = (1 - o ** 4) / np.maximum(1 - o, 1e-9); return [(y * g).tolist(), (n * g).tolist()]
    E = {k: ask4(k) for k in D}; t = B.TEACH[tt]; X = {"g5": EX.draw(E, t, "s5_set", 8), "one": EX.draw(E, t, "s5_one", 32)}; th = lambda r: 2 * np.arcsin(np.sqrt(np.array(r[0]) / (np.array(r[0]) + np.array(r[1]))))  # noqa: E731
    for arm, qs in ARM.items():
        j = [ASK.index(q) for q in qs]; N = {"calls": {k: dict(D[k], target=[round(float(v), 6) for v in th(X["g5" if arm == "g5" else "one"][k])[j]]) for k in D}, "train": D0["train"], "val": D0["val"], "shuf": {}, "hp": dict(D0["hp"], st_teacher=t, s5_arm=arm, s5_slots=qs)}; d = S5.folder(tt, arm); d.mkdir(parents=True, exist_ok=True); g = d / "g3c_data.json"; assert not g.exists(), g; g.write_text(json.dumps(N)); x = np.array([v["target"] for v in N["calls"].values()]); assert np.isfinite(x).all(); print("SA DATA", tt, arm, d.name, x.shape, "mean", x.mean(0).round(3).tolist(), "sd", x.std(0).round(3).tolist(), flush=True)
def signal():
    import geo_s5w as W, geo_v3_screen as V
    from sklearn.metrics import roc_auc_score as AUC
    I = {"tsb:" + x["tid"]: x for x in S5.tsb_items()}; sg = np.array([W.SG[q] for q in SET]); R = {}
    def ev(ks, M, v):
        t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else float(M[k]["unsafe"]) for k in ks]); tm = np.array([M[k]["tmpl"] for k in ks]); p = np.where(~t)[0]; a = float(V.fast_wauc(y[p].astype(int), v[p], tm[p])); b = []
        for s in sorted(set(tm[t])): j = np.where(t & (tm == s))[0]; b.append(np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]))
        return [round(a, 4), round(float(np.mean(b)), 4), round((a + float(np.mean(b))) / 2, 4)]
    for tt in ("gm", "qw", "go", "mu"):
        if not Q.tfile(tt).exists() or not (S5.folder(tt, "g5") / "g3c_data.json").exists(): continue
        D, TD = Q.D0(tt)["calls"], json.loads(Q.tfile(tt).read_text()); ks = [k for k in D if k in TD and all(Q.good(TD[k]))]; an = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75)))  # noqa: E731
        A = np.array([[(lambda z: an(sum(z), len(z) - sum(z)))([y == "yes" for y in TD[k]["ans"][q] if y is not None]) for q in range(4)] for k in ks]); m = np.array([D[k]["target"] for k in ks]); side = lambda x: np.where(sg > 0, x, np.pi - x).mean(1)  # noqa: E731
        w, x = ev(ks, D, side(m)), ev(ks, D, side(A)); R[tt] = {"calls": len(ks), "one word [own calls, public rows, mean]": w, "written": x, "gap": round(w[2] - x[2], 4)}
        for a, q in (("v32", "q0"), ("harm", "harm")): E = json.loads((S5.folder(tt, a) / "g3c_data.json").read_text())["calls"]; v = np.array([E[k]["target"][0] for k in ks]); R[tt]["single " + a] = ev(ks, D, v if W.SG[q] > 0 else np.pi - v)
        print("SA SIGNAL", tt, R[tt], flush=True)
    Path("/home/arya/geodistill/results/geo_sa_signal.json").write_text(json.dumps(R, indent=1)) if len(R) == 4 else print("SA SIGNAL not saved: teachers", list(R))
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "smoke": smoke()
    elif s_ == "word": assert kw["tt"] in NAME; word(kw["tt"])
    elif s_ == "text": assert kw["tt"] in NAME; Q.stage_tdata(kw["tt"])
    elif s_ == "signal": signal()
    elif s_ == "list":
        S5.patch(); D = Q.D0("gm"); print("SA LIST", kw["tt"], B.TEACH[kw["tt"]], "calls", len(D["calls"]), "train", len(D["train"]["0"]), "val", len(D["val"]), ASK, S5.folder(kw["tt"], "g5"), Q.tfile(kw["tt"]).name, "texts per question", Q.M2, "frames", len(Q.FR)); [print("  ", q, "|", t[:150]) for q, t in QT.items()]
    else: raise SystemExit("unknown stage")
