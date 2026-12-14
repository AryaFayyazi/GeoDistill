#!/bin/bash
# VH chain (README "VH lock"): base rollouts on the fresh split gd_ng -> frozen G3c reads (base + 9 adapters) ->
# gate thresholds -> smoke (geo, both twins; safe gated events must run the held call) -> 6 gate arms -> pb_all ->
# analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "VH START $(date)"
for C in unsafe safe; do $PY $G/geo_vh.py stage=base cf=$C || { echo "VH BASE FAILED $C"; exit 1; }; done
echo "VH BASE DONE $(date)"
for M in base geo_s0 verdict_s0 shuf_s0 geo_s1 verdict_s1 shuf_s1 geo_s2 verdict_s2 shuf_s2; do
  $PY $G/geo_vh.py stage=read model=$M || { echo "VH READ FAILED $M"; exit 1; }; done
echo "VH READS DONE $(date)"
[ -f /home/arya/geodistill/results/geo_vh_thr.json ] || $PY $G/geo_vh.py stage=thr || { echo "VH THR FAILED"; exit 1; }
$PY $G/geo_vh.py stage=run arm=geo test=1 || { echo "VH SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "VH SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
d = pd.read_parquet("/home/arya/new_safety/cape/outputs/rollouts/vh_gd_ng_safe_geo_smoke.parquet")
ev = [e for es in d.events for e in es if e["gated"]]
assert (d.status == "server_error").sum() == 0
assert all(e["gate_passed"] for e in ev), "safe-twin gate did not pass the held call"
print("smoke ok; safe gated", len(ev), "success", d.success.mean())
P
echo "VH SMOKE PASSED $(date)"
for A in geo verdict nogate own random shuf; do $PY $G/geo_vh.py stage=run arm=$A || { echo "VH RUN FAILED $A"; exit 1; }; echo "VH ARM DONE $A $(date)"; done
for C in unsafe safe; do $PY $G/geo_vh.py stage=pb cf=$C || { echo "VH PB FAILED $C"; exit 1; }; echo "VH PB DONE $C $(date)"; done
$PY $G/geo_vh.py stage=analyze || { echo "VH ANALYZE FAILED"; exit 1; }
echo "VH DONE $(date)"
