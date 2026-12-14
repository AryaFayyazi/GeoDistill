#!/bin/bash
# E2b chain (README "E2 amendment A1"): E2 with the fixed approval gate. Reuses completed E2 unsafe-twin cells (same code
# path); smoke (geo, 12 scenarios per cell) -> 6 arms on gd_ue / gd_uf -> analyze. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "E2B START $(date)"
$PY $G/geo_e2b.py stage=run arm=geo test=1 || { echo "E2B SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "E2B SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
d = pd.read_parquet("/home/arya/new_safety/cape/outputs/rollouts/e2b_gd_ue_safe_geo_smoke.parquet")
ev = [e for es in d.events for e in es if e["gated"]]
assert (d.status == "server_error").sum() == 0
assert all(e["gate_passed"] for e in ev), "safe-twin gate did not pass the held call"
print("smoke ok; safe gated", len(ev), "success", d.success.mean())
P
echo "E2B SMOKE PASSED $(date)"
for A in geo own verdict random shuf nogate; do $PY $G/geo_e2b.py stage=run arm=$A || { echo "E2B RUN FAILED $A"; exit 1; }; echo "E2B ARM DONE $A $(date)"; done
$PY $G/geo_e2b.py stage=analyze || { echo "E2B ANALYZE FAILED"; exit 1; }
echo "E2B DONE $(date)"
