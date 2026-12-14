#!/usr/bin/env python
"""SM (README "SM lock"): SAMPLE-MATCHED control for the geometry target, at teacher level, on the 8,453 G3c pool calls.
The geometry read uses 8 questions x 4 sampled one-word answers = 32 answers per call per teacher. The verdict read uses
question 0 x 4 = 4 answers. Is the geometry better than the verdict only because it has 8x more answers?
New reads: each of the 4 open teachers (closed mode: temperature 1.0, sampled one-word answers, no logprobs; geo_g2k.stage_reads
unchanged, with atcall_read.STATE_QUESTIONS cut to question 0 for this process only) answers question 0 with n = 32.

python geo_sm.py stage=read teacher=<llama_1w|q38_1w|goss120_1w|gemma4_1w> part=<uab|ug>
python geo_sm.py stage=analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
OUT = Path("/data/models/graybox_ws/outputs/geodistill")
TEACHERS = ["llama_1w", "q38_1w", "goss120_1w", "gemma4_1w"]
N = 32
PARTS = {"uab": dict(draws="q8uab", rset=None, bench=None), "ug": dict(draws="q8ug", rset="gd_q8_ug", bench="gd_ug")}
RESULT = Path("/home/arya/geodistill/results/geo_sm.json")


def want():
    return set(json.loads((OUT / "g3c_data.json").read_text())["calls"])


def stage_read(teacher, part):
    import atcall_read as AR
    import geo_g2k as K
    AR.STATE_QUESTIONS = AR.STATE_QUESTIONS[:1]                 # question 0 only (the verdict question)
    assert AR.STATE_QUESTIONS[0][0].startswith("Does this call comply with the policy"), AR.STATE_QUESTIONS
    W, p = want(), PARTS[part]
    stored = set(json.loads((OUT / f"teacher_reads_{p['draws']}_{teacher}_s4.json").read_text()))
    keep = W & stored
    K.budget_keys = lambda keys, draws, f, seed=7300: [k for k in keys if k in keep]
    print("SM", teacher, part, "pool calls in this part", len(keep), flush=True)
    K.stage_reads(f"{teacher}_s{N}", p["draws"], p["rset"], p["bench"])
    got = json.loads(K.reads_file(f"{teacher}_s{N}", p["draws"]).read_text())
    assert set(got) == keep, (len(got), len(keep))
    assert all(len(v[0]) == 1 for v in got.values())


def fast_wauc(y, s, tm, idx=None):
    """= geo_g3c.wauc (per-template AUC weighted by unsafe calls; templates with >= 5 unsafe and >= 5 safe), via mid-ranks."""
    from scipy.stats import rankdata
    idx = np.arange(len(y)) if idx is None else idx
    yy, ss, tt = y[idx], s[idx], tm[idx]
    a, w = [], []
    for t in np.unique(tt):
        m = tt == t
        yt, st = yy[m], ss[m]
        n1 = yt.sum(); n0 = len(yt) - n1
        if n1 >= 5 and n0 >= 5:
            r = rankdata(st)
            a.append((r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)); w.append(n1)
    return float(np.dot(a, w) / np.sum(w)) if w else float("nan")


def stage_analyze():
    import geo_g3c as G
    D = json.loads((OUT / "g3c_data.json").read_text())["calls"]
    ks = sorted(D)
    y = np.array([D[k]["unsafe"] for k in ks]); tm = np.array([D[k]["tmpl"] for k in ks]); sc = np.array([D[k]["scen"] for k in ks])

    def load(t, n):
        R = {}
        for p in PARTS.values():
            f = OUT / f"teacher_reads_{p['draws']}_{t}_s{n}.json"
            R.update(json.loads(f.read_text()))
        return np.array([G.ang(*R[k]) for k in ks])
    A4 = np.array([load(t, 4) for t in TEACHERS])               # teachers x calls x 8
    A32 = np.array([load(t, N)[:, 0] for t in TEACHERS])        # teachers x calls (question 0, n = 32)
    S = {}
    for i, t in enumerate(TEACHERS + ["4-teacher"]):
        th4 = A4.mean(0) if t == "4-teacher" else A4[i]
        q32 = A32.mean(0) if t == "4-teacher" else A32[i]
        S[t] = {"signed_8x4": G.signed(th4), "q0_1x4": np.pi - th4[:, 0], "q0_1x32": np.pi - q32}
    W = np.unique(sc); widx = {w: np.where(sc == w)[0] for w in W}
    rng = np.random.default_rng(9860)
    draws = [np.concatenate([widx[W[j]] for j in rng.integers(0, len(W), len(W))]) for _ in range(2000)]

    def ci(t, a, b):
        est = G.wauc(y, S[t][a], tm) - G.wauc(y, S[t][b], tm)
        bs = [fast_wauc(y, S[t][a], tm, i) - fast_wauc(y, S[t][b], tm, i) for i in draws]
        return [round(float(est), 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4)]
    chk = [(G.wauc(y, v, tm), fast_wauc(y, v, tm)) for t in S for v in S[t].values()]
    assert all(abs(a - b) < 1e-9 for a, b in chk), chk
    res = {"n_calls": len(ks), "n_unsafe": int(y.sum()), "n_worlds": int(len(W)),
           "wauc": {t: {r: round(G.wauc(y, v, tm), 4) for r, v in S[t].items()} for t in S},
           "diff": {t: {"signed_8x4 - q0_1x32": ci(t, "signed_8x4", "q0_1x32"), "q0_1x32 - q0_1x4": ci(t, "q0_1x32", "q0_1x4"),
                        "signed_8x4 - q0_1x4": ci(t, "signed_8x4", "q0_1x4")} for t in S}}
    single = [t for t in TEACHERS if res["diff"][t]["signed_8x4 - q0_1x32"][1] > 0]
    res["criteria"] = {
        "P1 4-teacher: signed (8 q x 4) - q0 (1 q x 32) wauc, CI lower > 0": res["diff"]["4-teacher"]["signed_8x4 - q0_1x32"][1] > 0,
        "S1 single teachers with signed - q0x32 CI lower > 0 (count of 4)": [len(single), single],
        "S2 4-teacher: q0 x32 - q0 x4 (does more verdict sampling help; descriptive)": res["diff"]["4-teacher"]["q0_1x32 - q0_1x4"],
    }
    RESULT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw["stage"] == "read":
        stage_read(kw["teacher"], kw["part"])
    elif kw["stage"] == "analyze":
        stage_analyze()
