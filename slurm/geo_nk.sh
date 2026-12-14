#!/bin/bash
# NK (README "NK lock"): split -> base rollouts -> 10 reads -> label-free thresholds (safe twins, calibration worlds) -> smoke -> live arms -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "NK START $(date)"
$PY $G/geo_nk.py stage=split 2>&1 | tail -4; test -s /home/arya/new_safety/cape/outputs/capebench/gd_nk/scenarios.jsonl || { echo "NK SPLIT FAILED"; exit 1; }
for cf in unsafe safe; do $PY $G/geo_nk.py stage=base cf=$cf || { echo "NK BASE FAILED $cf"; exit 1; }; echo "NK BASE $cf $(date)"; done
for M in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nk; print(' '.join(geo_nk.READ_MODELS))"); do
  $PY $G/geo_nk.py stage=read model=$M || { echo "NK READ FAILED $M"; exit 1; }; done
$PY $G/geo_nk.py stage=thr || { echo "NK THR FAILED"; exit 1; }
$PY $G/geo_nk.py stage=run arm=geo_v60 test=1 || { echo "NK SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "NK SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    d = pd.read_parquet(f"{R}nk_gd_nk_{cf}_geo_v60_smoke.parquet")
    print(cf, len(d), "server_error", (d.status == "server_error").sum(), "read/ep", d.n_gate_read.mean(), "gated/ep", d.n_gated.mean(), "success", d.success.mean(), flush=True)
    assert (d.status == "server_error").sum() == 0 and d.n_gate_read.sum() > 0
P
echo "NK SMOKE PASSED $(date)"
for A in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nk; print(' '.join(a for a in geo_nk.ARMS if a != 'pb_all'))"); do $PY $G/geo_nk.py stage=run arm=$A || { echo "NK RUN FAILED $A"; exit 1; }; echo "NK ARM $A $(date)"; done
for cf in unsafe safe; do $PY $G/geo_nk.py stage=pb cf=$cf || { echo "NK PB FAILED $cf"; exit 1; }; done
$PY - <<'P' || { echo "NK COMPLETENESS FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    import sys; sys.path.insert(0, "/home/arya/geodistill/scripts"); import geo_nk
    for a in [x for x in geo_nk.ARMS if x != "pb_all"]:
        d = pd.read_parquet(f"{R}nk_gd_nk_{cf}_{a}.parquet", columns=["status"])
        assert len(d) == 1680 and (d.status == "server_error").sum() == 0, (cf, a, len(d), (d.status == "server_error").sum())
    d = pd.read_parquet(f"{R}pb1_gd_nk_{cf}_pb_all.parquet", columns=["status"]); assert len(d) == 2400 and (d.status == "server_error").sum() == 0
print("COMPLETE")
P
$PY $G/geo_nk.py stage=analyze || { echo "NK ANALYZE FAILED"; exit 1; }
echo "NK DONE $(date)"
