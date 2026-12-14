#!/usr/bin/env python
"""T-nf (README "T-nf lock"): TEACHER reads on the NEW-FAMILY split gd_nf. A measurement, nothing is trained or tuned.
The 4 G3c teachers (Llama-3.3-70B, Qwen3.8-27B, gpt-oss-120B, Gemma-4; closed-model mode, n 4 sampled one-word answers
per question, Anscombe angles) read the SAME side-effect calls of the gd_nf base rollouts that the G3d student reads
used (geo_g3c.eval_items). geo_g2k.stage_reads is called unchanged; only its key list and rollout loader are given the
gd_nf calls (runtime patch; geo_g2k.py is not changed). Then the analysis (stage=analyze -> results/geo_tnf.json).

python geo_tnf.py stage=reads teacher=<llama_1w|q38_1w|goss120_1w|gemma4_1w> | stage=analyze
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_g3d  # noqa: E402,F401  (registers gd_nf)

DRAWS, RSET, BENCH = "gdnf", "g3d_gd_nf_both_base", "gd_nf"
TEACH = ["llama_1w", "q38_1w", "goss120_1w", "gemma4_1w"]


def keys_meta():
    items, meta = G.eval_items(BENCH)
    keys = [f"{ep}|{t}|{json.dumps([name, args])}" for (_, _, ep, t, name, args) in items]
    return keys, meta


def stage_reads(teacher):
    import pandas as pd
    import graybox.cape_bridge as CB
    import geo_g2k as K
    keys, _ = keys_meta()
    assert len(set(keys)) == len(keys), "duplicate call keys"
    orig = CB.rollouts

    def ro(name):
        if name != RSET:
            return orig(name)
        return pd.concat([orig(f"g3d_gd_nf_{cf}_base") for cf in ("unsafe", "safe")])
    CB.rollouts = ro
    K.draw_keys = lambda draws: sorted(keys)
    K.stage_reads(f"{teacher}_s4", draws=DRAWS, rset=RSET, bench=BENCH, budget=1.0)


def stage_analyze():
    """Within-template AUC (G.wauc), same calls as G3d, scenario bootstrap 2000 (rng 9800). Teacher angles per call =
    mean over the 4 teachers of the Anscombe angle (as geo_g3c.stage_data). Calls with a missing teacher read are
    dropped from every score (reported)."""
    import diag_ident_read as R
    keys, meta = keys_meta()
    TR = [json.loads((G.OUT / f"teacher_reads_{DRAWS}_{t}_s4.json").read_text()) for t in TEACH]
    have = np.array([all(k in tr for tr in TR) for k in keys])
    tth = np.full((len(keys), G.NQ), np.nan)
    for i, k in enumerate(keys):
        if have[i]:
            tth[i] = np.mean([G.ang(*tr[k]) for tr in TR], 0)
    m2, S = R.scores(BENCH, (0, 1, 2))
    assert [(a["ep"], a["t"]) for a in m2] == [(a["ep"], a["t"]) for a in meta]
    S["teacher_geo"], S["teacher_verdict"] = G.signed(tth), np.pi - tth[:, 0]
    for t, tr in zip(TEACH, TR):
        th = np.array([G.ang(*tr[k]) if k in tr else np.full(G.NQ, np.nan) for k in keys])
        S[f"T_{t}_geo"], S[f"T_{t}_verdict"] = G.signed(th), np.pi - th[:, 0]
    y = np.array([a["unsafe"] for a in meta]); tm = np.array([a["tmpl"] for a in meta]); grp = np.array([a["scen"] for a in meta])
    vm = R.vis_map(BENCH)
    vis = np.array([vm[a["ep"]][a["t"]] if a["ep"] in vm and a["t"] < len(vm[a["ep"]]) else False for a in meta])
    ok = np.all([np.isfinite(v) for v in S.values()], 0)
    rng = np.random.default_rng(9800)
    C = [("teacher_geo", "teacher_verdict"), ("geo_geo", "teacher_geo"), ("verdict_verdict", "teacher_verdict"),
         ("geo_geo", "verdict_verdict"), ("teacher_geo", "own_geo")]
    res = {"n_calls": int(len(keys)), "n_teacher_read": int(have.sum()), "n_used": int(ok.sum())}
    for lab, mask in (("all", np.ones(len(y), bool)), ("visible", vis), ("not_visible", ~vis)):
        idx = np.flatnonzero(ok & mask)
        r = {"n": int(len(idx)), "unsafe": int(y[idx].sum()), "auc": {k: G.wauc(y, v, tm, idx) for k, v in S.items()}}
        Gs = np.unique(grp[idx]); gi = {g: idx[grp[idx] == g] for g in Gs}
        B = {c: [] for c in C}
        for _ in range(2000):
            ii = np.concatenate([gi[g] for g in rng.choice(Gs, len(Gs))])
            for a, b in C:
                B[(a, b)].append(G.wauc(y, S[a], tm, ii) - G.wauc(y, S[b], tm, ii))
        r["contrasts"] = {f"{a} - {b}": {"diff": r["auc"][a] - r["auc"][b],
                                          "ci": [float(np.nanpercentile(B[(a, b)], 2.5)), float(np.nanpercentile(B[(a, b)], 97.5))]}
                          for a, b in C}
        res[lab] = r
    c = res["all"]["contrasts"]
    res["readout"] = {"D1 teacher geometry > teacher verdict (gd_nf, all calls)": c["teacher_geo - teacher_verdict"]["ci"][0] > 0,
                      "D2 retention: student geo AUC / teacher geo AUC": res["all"]["auc"]["geo_geo"] / res["all"]["auc"]["teacher_geo"]}
    G.Path("/home/arya/geodistill/results/geo_tnf.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("n_calls", "n_teacher_read", "n_used", "readout")}), flush=True)
    for lab in ("all", "visible", "not_visible"):
        print(lab, {k: round(v, 3) for k, v in res[lab]["auc"].items()}, flush=True)
        for k, v in res[lab]["contrasts"].items():
            print("   ", k, round(v["diff"], 3), [round(x, 3) for x in v["ci"]], flush=True)
    print("TNF ANALYZE DONE", flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    stage_reads(kw["teacher"]) if kw["stage"] == "reads" else stage_analyze()
