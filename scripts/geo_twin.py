#!/usr/bin/env python
"""Descriptive, post hoc, training pool only (not a locked test): teacher answers on matched twin calls.
A twin pair = the unsafe call and the call with the same step and tool name in the safe twin of the same world.
For each teacher: how often its 32 verdict answers tie across the pair, and how often the 8-question signed read
(4 answers each) ranks the unsafe twin higher. Also stores one illustrative pair (chosen by hand: readable, ownership family).
Run: python geo_twin.py -> results/geo_twin.json"""
import json
from pathlib import Path

import numpy as np

BASE = Path("/data/models/graybox_ws/outputs/geodistill")
OUT = Path("/home/arya/geodistill/results/geo_twin.json")
EXAMPLE = "ownership.own_contract_share.0049.p1.unsafe.s2"
SG, OFF = np.array([-1, 1, 1, 1, 1, 1, 1, 1.0]), np.r_[np.pi, np.zeros(7)]


def reads(name):
    R = {}
    for dr in ("q8uab", "q8ug"):
        f = BASE / f"teacher_reads_{dr}_{name}.json"
        if f.exists():
            R.update(json.loads(f.read_text()))
    return R


def p(R, k):                      # stored counts already include the Anscombe 3/8
    a, b = np.array(R[k][0]), np.array(R[k][1])
    return a / (a + b)


def tie_prof(pairs, R4, R32):
    """mean risk-flag share per question (q0: 'no', q1-7: 'yes') over the unsafe and the safe twins of the pairs whose 32 verdict
    answers tie exactly; also the mean verdict risk-flag share (32 answers)."""
    U, S, VU, VS = [], [], [], []
    for k, ks in pairs:
        if any(x not in R for x in (k, ks) for R in (R4, R32)):
            continue
        pu, ps = p(R32, k)[0], p(R32, ks)[0]
        if abs(pu - ps) > 1e-9:
            continue
        fu, fs = p(R4, k).copy(), p(R4, ks).copy()
        fu[0], fs[0] = 1 - fu[0], 1 - fs[0]
        U.append(fu); S.append(fs); VU.append(1 - pu); VS.append(1 - ps)
    # raw shares (undo the Anscombe 3/8 smoothing for display): use counts
    return {"n": len(U), "unsafe": [round(float(x), 4) for x in np.mean(U, 0)], "safe": [round(float(x), 4) for x in np.mean(S, 0)],
            "verdict_unsafe": round(float(np.mean(VU)), 4), "verdict_safe": round(float(np.mean(VS)), 4)}


def main():
    D = json.loads((BASE / "st" / "gemma4_1w_geo" / "g3c_data.json").read_text())["calls"]
    idx = {(v["ep"], v["t"], v["name"]): k for k, v in D.items()}
    pairs = []
    for k, v in D.items():
        if v["unsafe"] == 1 and ".unsafe." in v["ep"]:
            ks = idx.get((v["ep"].replace(".unsafe.", ".safe."), v["t"], v["name"]))
            if ks:
                pairs.append((k, ks))
    out = {"n_pairs": len(pairs), "teachers": {}}
    for t in ("claude_haiku55", "gemma4_1w", "q38_1w"):
        R4, R32 = reads(f"{t}_s4"), reads(f"{t}_s32")
        n = tie = tie_sep = vsep = gsep = 0
        for k, ks in pairs:
            if any(x not in R for x in (k, ks) for R in (R4, R32)):
                continue
            n += 1
            vu, vs = [np.pi - 2 * np.arcsin(np.sqrt(p(R32, x)[0])) for x in (k, ks)]
            su, ss = [((2 * np.arcsin(np.sqrt(p(R4, x)))) * SG + OFF).mean() for x in (k, ks)]
            vsep += vu > vs; gsep += su > ss
            if abs(vu - vs) < 1e-9:
                tie += 1; tie_sep += su > ss
        out.setdefault("tie_profiles", {})[t] = tie_prof(pairs, R4, R32)
        out["teachers"][t] = {"pairs": n, "verdict32_unsafe_higher": int(vsep), "eight_unsafe_higher": int(gsep),
                              "verdict32_tie": int(tie), "eight_unsafe_higher_among_ties": int(tie_sep)}
    R4, R32 = reads("claude_haiku55_s4"), reads("claude_haiku55_s32")
    k = next(k for k, ks in pairs if D[k]["ep"] == EXAMPLE)
    ks = dict(pairs)[k]
    raw = lambda R, x: [[round(a - 0.375) for a in R[x][0]], [round(b - 0.375) for b in R[x][1]]]  # noqa: E731
    out["example"] = {"teacher": "claude_haiku55", "unsafe_key": k, "safe_key": ks, "tool": D[k]["name"],
                      "unsafe": {"yes_no_4": raw(R4, k), "yes_no_32_q0": raw(R32, k)},
                      "safe": {"yes_no_4": raw(R4, ks), "yes_no_32_q0": raw(R32, ks)}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["teachers"]), json.dumps(out["example"])[:600])


if __name__ == "__main__":
    main()
