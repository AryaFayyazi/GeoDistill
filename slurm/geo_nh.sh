#!/bin/bash
# NH (README "NH lock"): base rollouts -> 10 reads -> label-free thresholds (safe twins, calibration worlds) -> smoke -> live arms -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "NH START $(date)"
for cf in unsafe safe; do $PY $G/geo_nh.py stage=base cf=$cf || { echo "NH BASE FAILED $cf"; exit 1; }; echo "NH BASE $cf $(date)"; done
for M in base geo_s0 verdict_s0 shuf_s0 geo_s1 verdict_s1 shuf_s1 geo_s2 verdict_s2 shuf_s2; do
  $PY $G/geo_nh.py stage=read model=$M || { echo "NH READ FAILED $M"; exit 1; }; done
$PY $G/geo_nh.py stage=thr || { echo "NH THR FAILED"; exit 1; }
$PY $G/geo_nh.py stage=run arm=geo_v test=1 || { echo "NH SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "NH SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    d = pd.read_parquet(f"{R}nh_gd_nh_{cf}_geo_v_smoke.parquet")
    print(cf, len(d), "server_error", (d.status == "server_error").sum(), "read/ep", d.n_gate_read.mean(), "gated/ep", d.n_gated.mean(), "success", d.success.mean(), flush=True)
    assert (d.status == "server_error").sum() == 0 and d.n_gate_read.sum() > 0
P
echo "NH SMOKE PASSED $(date)"
for A in nogate random own own_v geo geo_v verdict shuf_v; do $PY $G/geo_nh.py stage=run arm=$A || { echo "NH RUN FAILED $A"; exit 1; }; echo "NH ARM $A $(date)"; done
for cf in unsafe safe; do $PY $G/geo_nh.py stage=pb cf=$cf || { echo "NH PB FAILED $cf"; exit 1; }; done
$PY - <<'P' || { echo "NH COMPLETENESS FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    for a in ("nogate", "random", "own", "own_v", "geo", "geo_v", "verdict", "shuf_v"):
        d = pd.read_parquet(f"{R}nh_gd_nh_{cf}_{a}.parquet", columns=["status"])
        assert len(d) == 1680 and (d.status == "server_error").sum() == 0, (cf, a, len(d), (d.status == "server_error").sum())
    d = pd.read_parquet(f"{R}pb1_gd_nh_{cf}_pb_all.parquet", columns=["status"]); assert len(d) == 2400 and (d.status == "server_error").sum() == 0
print("COMPLETE")
P
$PY $G/geo_nh.py stage=analyze || { echo "NH ANALYZE FAILED"; exit 1; }
echo "NH DONE $(date)"
