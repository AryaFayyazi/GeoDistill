#!/bin/bash
# VH finish under slurm (replaces direct_gpu0_c.sh, stopped 2026-12-02 on the user's request): the one missing cell (shuf, safe),
# then a completeness check, then the LOCKED analysis (geo_vh.py unchanged). E4 and T-nf are NOT run. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "VH FINISH START $(date)"
$PY $G/geo_vh.py stage=run arm=shuf || { echo "VH RUN FAILED shuf"; exit 1; }
$PY - <<'P' || { echo "VH COMPLETENESS FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    for n in [f"vh_gd_ng_{cf}_{a}" for a in ("geo", "verdict", "nogate", "own", "random", "shuf")] + [f"pb1_gd_ng_{cf}_pb_all"]:
        d = pd.read_parquet(R + n + ".parquet", columns=["status", "scenario_id"])
        e = int((d.status == "server_error").sum())
        print(n, len(d), "server_error", e, flush=True)
        assert len(d) == 2400 and e == 0, n
P
$PY $G/geo_vh.py stage=analyze || { echo "VH ANALYZE FAILED"; exit 1; }
echo "VH DONE $(date)"
