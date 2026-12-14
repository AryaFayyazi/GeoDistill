#!/usr/bin/env python
"""POST HOC robustness (copy for MJ, 2026-12-09: arms + maj8, pairs geo_v-maj8_v and maj8_v-v4_v; rng 9962. Original 2026-12-07; old ST splits nf/ng/nh/nk; answers the independent review W5). Hierarchical bootstrap for the
ST comparisons: resample the 12 harm FAMILIES (3 per split, pooled over the 4 splits) with replacement AND the 3 training seeds
of each arm with replacement. Estimate = per-template AUC (fast_wauc definition) weighted by unsafe calls, over all templates of
the drawn families. Also per-family and per-base-template sign counts. Read-outs: verdict _v; combined _c = z(v) + z(s) with z from
the calibration-world safe calls of each split (label-free)."""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as S  # noqa: E402

NB = 4000
ARMS = {"geo": "geo", "v4": "verdict", "v32": "verdict", "maj8": "geo"}
MS = sorted(set(tuple(sorted(c)) for c in itertools.product(range(3), repeat=3)))


def tauc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def run(t, rng):
    rows = []     # per (template): fam, weight, {arm: {multiset: auc}}
    for sp in S.SPLITS:
        thb, meta = S.scores(S.BASE, "base", sp)
        TH = {a: [S.scores(S.ST / f"{t}_{a}", f"{ARMS[a]}_s{s}", sp)[0] for s in (0, 1, 2)] for a in ARMS}
        ok = np.all([np.isfinite(x).all(1) for a in TH for x in TH[a]] + [np.isfinite(thb).all(1)], 0)
        meta = [m for m, o in zip(meta, ok) if o]
        y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
        cal = np.array([S.is_calib(m["scen"]) and m["twin"] == "safe" for m in meta])
        sc = {}
        for a in ARMS:
            for ms in MS:
                th = [TH[a][i][ok] for i in ms]
                v = np.mean([np.pi - x[:, 0] for x in th], 0); s = np.mean([G.signed(x) for x in th], 0)
                sc[(f"{a}_v", ms)] = v
                if a == "geo":
                    sc[("geo_c", ms)] = (v - v[cal].mean()) / v[cal].std() + (s - s[cal].mean()) / s[cal].std()
        sc[("own_v", None)] = np.pi - thb[ok, 0]
        for tp in np.unique(tm):
            m = tm == tp; n1 = y[m].sum()
            if n1 < 5 or m.sum() - n1 < 5:
                continue
            rows.append({"sp": sp, "fam": f"{sp}:{tp.split('_')[0]}", "base": f"{sp}:{re.sub(r'_v$', '', tp)}", "w": int(n1),
                         "auc": {k: tauc(y[m], x[m]) for k, x in sc.items()}})
    fams = sorted(set(r["fam"] for r in rows)); fidx = {f: [i for i, r in enumerate(rows) if r["fam"] == f] for f in fams}
    W = np.array([r["w"] for r in rows], float)
    out = {"n_families": len(fams), "n_templates": len(rows), "tests": {}}
    for a, b in (("geo_v", "maj8_v"), ("maj8_v", "v4_v"), ("geo_v", "v4_v")):
        def A(arm, ms):
            return np.array([r["auc"][(arm, None if arm == "own_v" else ms)] for r in rows])
        full = (MS.index((0, 1, 2)))
        d0 = A(a, MS[full]) - A(b, MS[full])
        est = float(np.dot(d0, W) / W.sum())
        cache = {(arm, ms): A(arm, ms) for arm in (a, b) for ms in MS}
        bs = []
        for _ in range(NB):
            pick = rng.integers(0, len(fams), len(fams))
            cnt = np.zeros(len(rows))
            for j in pick:
                cnt[fidx[fams[j]]] += 1
            sa = tuple(sorted(rng.integers(0, 3, 3))); sb = tuple(sorted(rng.integers(0, 3, 3)))
            d = cache[(a, sa)] - cache[(b, sb if b != "own_v" else sa)]
            ww = W * cnt
            bs.append(np.dot(d, ww) / ww.sum())
        famd = {f: float(np.dot(d0[fidx[f]], W[fidx[f]]) / W[fidx[f]].sum()) for f in fams}
        bases = sorted(set(r["base"] for r in rows))
        based = [np.dot(d0[[i for i, r in enumerate(rows) if r["base"] == bb]], W[[i for i, r in enumerate(rows) if r["base"] == bb]]) for bb in bases]
        out["tests"][f"{a} - {b}"] = {"est": round(est, 4), "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                                      "families_positive": f"{sum(v > 0 for v in famd.values())}/{len(famd)}",
                                      "base_templates_positive": f"{sum(x > 0 for x in based)}/{len(based)}",
                                      "per_family": {f: round(v, 4) for f, v in famd.items()}}
        print(t, a, "-", b, out["tests"][f"{a} - {b}"]["est"], out["tests"][f"{a} - {b}"]["ci95"],
              out["tests"][f"{a} - {b}"]["families_positive"], out["tests"][f"{a} - {b}"]["base_templates_positive"], flush=True)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(9960)
    R = {"q38_1w": run("q38_1w", np.random.default_rng(9962))}
    Path("/home/arya/geodistill/results/posthoc_hier_boot_mj.json").write_text(json.dumps(R, indent=1))
