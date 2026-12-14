#!/usr/bin/env python
"""CPU test of geo_nm.py on the EXISTING gd_nl data (no GPU, no new split): stage_thr (z parameters + thresholds), the live
score path (E.score_from_reads after geo_nm._e() patches) equals the offline score used for the cut, stage_offline runs, and
the dry analysis. Writes only to a scratch root. Run with the cape venv from /home/arya/new_safety/cape."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_nm as M  # noqa: E402
import geo_g3c as G  # noqa: E402

tmp = Path(tempfile.mkdtemp())
M.SPLIT = "gd_nl"
G.BASE_TAG["gd_nl"], G.SPLIT_SETS["gd_nl"] = "nl", "gd_nl"
M.NKROOT, M.ZFILE, M.OFFRES = tmp, tmp / "results/geo_nm_z.json", tmp / "geo_nm_offline.json"
M.READ_MODELS = ["base"] + [f"st{a}_s{s}" for s in (0, 1, 2) for a in ("geo", "v4", "v32")]   # gemma4 ST reads exist on gd_nl
src = M.RO / "nl_gd_nl_safe_base.parquet"
link = M.RO / "nm_gd_nl_safe_base.parquet"
made = False
if not link.exists():
    link.symlink_to(src)
    made = True
try:
    M.stage_thr()
    T = json.loads((tmp / "results/geo_nm_thr.json").read_text())
    assert set(T["thr"]) == {a for a in M.GATED if not a.startswith("random")} and set(T["z"]) == set(M.COMB)
    print("thr OK", {k: round(v, 3) for k, v in T["thr"].items()})
    # live score == offline score for 50 calls per reader
    E = M._e()
    for r in ("geo_c", "own_c", "own", "own_v", "verdict"):
        off = M.scores(r)
        srcm = M.SRC[r]
        ths = [G.load_scores("base", "gd_nl")[1]] if srcm == "base" else [G.load_scores(f"{srcm}_s{s}", "gd_nl")[1] for s in (0, 1, 2)]
        idx = [i for i in range(0, len(off), max(1, len(off) // 50)) if np.isfinite(off[i])][:50]
        for i in idx:
            th = np.stack([t[i] for t in ths])                       # (n_seeds, NQ)
            if r in M.ONE_Q:
                th = th[:, :1]
            py, pn = np.sin(th / 2) ** 2, np.cos(th / 2) ** 2
            live = E.score_from_reads(f"{r}25", py, pn)
            assert abs(live - off[i]) < 1e-6, (r, i, live, off[i])
    print("live == offline score OK")
    M.stage_offline()
    O = json.loads(M.OFFRES.read_text())
    print("offline OK", O["wauc"], json.dumps(O["criteria"]))
    M.stage_dry()
    print("ALL OK")
finally:
    if made:
        link.unlink()
    shutil.rmtree(tmp)
