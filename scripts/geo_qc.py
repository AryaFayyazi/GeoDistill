#!/usr/bin/env python
"""QC (README "QC lock"): does the COMBINED read-out of the geometry student fix the equal-cost gate loss of the q38 student?
Prospective, offline, on the fresh split gd_nm (base rollouts from the NM job; no q38 file on gd_nm exists at lock time).
Post hoc motivation (results/posthoc_diag_q38_1w.json, old splits nf/ng/nh/nk): the ST lock scored the geometry student with its
question-0 verdict only (geo_v). Its combined read geo_c = z(v) + z(s) (the NM read-out, fixed 2026-12-05 before any q38 student
read existed) had a lower gate residual than the equal-cost verdict student v32 at B .25 on 3/4 old splits and at B .60 on 4/4.

Students: the ST q38_1w adapters (geo, v4, v32; seeds 0-2), unchanged, linked as OUT/lora_g3c_sq{geo,v4,v32}_s{0,1,2}.
Scores (fixed in advance; higher = unsafe; calls = first calls, as in the NM offline companion):
  geo_c      : z(geo_v) + z(geo_s); z = mean, SD of the calibration-world safe first calls (label-free)    THE METHOD
  geo_v      : verdict read-out of the same student (the ST read-out; descriptive)
  v32_v      : equal-API-cost 1-question verdict student, verdict read-out                                THE KEY BASELINE
  v4_v, v4_s, v4_c, v32_s, v32_c, own_v, own_s, own_c : every other baseline read-out (as NM O2)

python geo_qc.py stage=links | stage=read model=<m> | stage=analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_nm as M  # noqa: E402
import geo_sk1 as K  # noqa: E402

T, PFX = "q38_1w", "sq"
LINKS = {f"lora_g3c_{PFX}{n}_s{s}": f"st/{T}_{n}/lora_g3c_{m}_s{s}" for s in (0, 1, 2)
         for n, m in (("geo", "geo"), ("v4", "verdict"), ("v32", "verdict"))}
READ_MODELS = [f"{PFX}{a}_s{s}" for s in (0, 1, 2) for a in ("geo", "v4", "v32")]
RES = Path("/home/arya/geodistill/results/geo_qc_q38_gd_nm.json")
NB = 2000


def stage_links():
    for name, rel in LINKS.items():
        src, dst = G.OUT / rel, G.OUT / name
        assert (src / "adapter_config.json").exists(), f"missing ST adapter {src}"
        if dst.is_symlink() or dst.exists():
            assert dst.resolve() == src.resolve(), f"{dst} exists and points elsewhere"
            continue
        dst.symlink_to(src)
    print("QC LINKS OK", T, len(LINKS), flush=True)


def scores_all(pfx=PFX):
    keep, meta = M.first_calls()
    cal = keep & np.array([m["twin"] == "safe" and M.is_calib(m["scen"]) for m in meta])
    S = {}
    for name, src in (("geo", f"{pfx}geo"), ("v4", f"{pfx}v4"), ("v32", f"{pfx}v32"), ("own", "base")):
        ths = [G.load_scores("base", M.SPLIT)[1]] if src == "base" else [G.load_scores(f"{src}_s{s}", M.SPLIT)[1] for s in (0, 1, 2)]
        v, s = M.vs_from_angles(ths)
        z = [float(np.nanmean(v[cal])), float(np.nanstd(v[cal])), float(np.nanmean(s[cal])), float(np.nanstd(s[cal]))]
        S[f"{name}_v"], S[f"{name}_s"], S[f"{name}_c"] = v, s, M.zcomb(v, s, z)
    S = {k: x[keep] for k, x in S.items()}
    meta = [m for m, k in zip(meta, keep) if k]
    ok = np.all([np.isfinite(x) for x in S.values()], 0)
    return {k: x[ok] for k, x in S.items()}, [m for m, o in zip(meta, ok) if o], int((~ok).sum())


def stage_analyze(seed=9951, pfx=PFX, res_path=RES):
    from geo_sm import fast_wauc
    rng = np.random.default_rng(seed)
    S, meta, nd = scores_all(pfx)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); w = np.array([M.world(m["scen"]) for m in meta])
    W = np.unique(w); widx = {u: np.where(w == u)[0] for u in W}
    bd = [np.concatenate([widx[W[j]] for j in rng.integers(0, len(W), len(W))]) for _ in range(NB)]
    base = [k for k in S if not k.startswith("geo")]
    res = {"split": M.SPLIT, "teacher": T if pfx == PFX else pfx, "n_calls": int(len(y)), "n_dropped": nd, "n_unsafe": int(y.sum()),
           "wauc": {k: round(fast_wauc(y, x, tm), 4) for k, x in S.items()}, "diff_wauc": {}, "gate": {}}
    for a, b in [("geo_c", b) for b in base] + [("geo_v", "v32_v")]:
        f = lambda i, a=a, b=b: fast_wauc(y, S[a], tm, i) - fast_wauc(y, S[b], tm, i)  # noqa: E731
        bs = [f(i) for i in bd]
        res["diff_wauc"][f"{a} - {b}"] = [round(float(f(np.arange(len(y)))), 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4)]
    for B in (0.10, 0.25, 0.60):
        g = {k: K.gate_resid(meta, x, B) for k, x in S.items()}
        row = {k: {"resid": round(float(np.mean([q[1] for q in g[k][0].values()])), 4), "test_burden": round(g[k][1], 3)} for k in g}
        for a, b in [("geo_c", b) for b in base] + [("geo_v", "v32_v")]:
            eps = sorted(g[a][0]); ww = np.array([g[a][0][e][0] for e in eps])
            d = np.array([g[a][0][e][1] - g[b][0][e][1] for e in eps])
            Wg = np.unique(ww); sm = np.array([d[ww == u].sum() for u in Wg]); ct = np.array([(ww == u).sum() for u in Wg])
            bs = [sm[j].sum() / ct[j].sum() for j in (rng.integers(0, len(Wg), len(Wg)) for _ in range(NB))]
            row[f"{a} - {b} resid"] = [round(float(sm.sum() / ct.sum()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        res["gate"][str(B)] = row
    g10, g25, g60, dw = res["gate"]["0.1"], res["gate"]["0.25"], res["gate"]["0.6"], res["diff_wauc"]
    res["criteria"] = {
        "P1 geo_c - v32_v gate residual B 0.25 CI upper < 0 (equal API cost, at the deployment gate)": g25["geo_c - v32_v resid"][2] < 0,
        "S1 geo_c - v32_v gate residual B 0.10 and 0.60 CI upper < 0": [g10["geo_c - v32_v resid"][2] < 0, g60["geo_c - v32_v resid"][2] < 0],
        "S2 geo_c - v32_v wauc CI lower > 0": dw["geo_c - v32_v"][1] > 0,
        "S3 geo_c - every baseline read-out gate residual B 0.25 CI upper < 0 (= NM O2 for this teacher)": all(g25[f"geo_c - {b} resid"][2] < 0 for b in base),
        "S4 geo_v - v32_v gate residual B 0.25 and wauc (descriptive: the ST read-out)": [g25["geo_v - v32_v resid"], dw["geo_v - v32_v"]],
        "B check: geo_c and v32_v test burden within max(0.10, 0.25 B) of B": all(
            abs(res["gate"][str(B)][k]["test_burden"] - B) <= max(0.10, 0.25 * B) for B in (0.10, 0.25, 0.60) for k in ("geo_c", "v32_v")),
    }
    res["PASS_primary"] = bool(res["criteria"][next(iter(res["criteria"]))])
    nmo = Path("/home/arya/geodistill/results/geo_nm_offline.json")
    if nmo.exists() and pfx == PFX:                      # replication on the NM teacher (its locked O2 component; descriptive here)
        o = json.loads(nmo.read_text())
        res["nm_teacher_replication"] = {"teacher": o["teacher"], "geo_c - v32_v resid B 0.25": o["gate"]["0.25"].get("geo_c - v32_v resid")}
    res_path.write_text(json.dumps(res, indent=1))
    print("QC", json.dumps(res), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "links":
        stage_links()
    elif st == "read":
        assert kw["model"] in READ_MODELS
        G.stage_read(kw["model"], M.SPLIT)
    elif st == "analyze":
        stage_analyze()
