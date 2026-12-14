#!/bin/bash
# G3d + E3 chain (README "G3d lock"): base rollouts on the NEW-FAMILY split gd_nf -> frozen G3c reads (base + 9 adapters)
# -> G3d analysis -> E3 (E2 gate unchanged on gd_nf): thresholds, smoke, 6 arms, analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "G3D START $(date)"
for C in unsafe safe; do $PY $G/geo_g3d.py stage=base cf=$C || { echo "G3D BASE FAILED $C"; exit 1; }; done
echo "G3D BASE DONE $(date)"
for M in base geo_s0 verdict_s0 shuf_s0 geo_s1 verdict_s1 shuf_s1 geo_s2 verdict_s2 shuf_s2; do
  $PY $G/geo_g3d.py stage=read model=$M || { echo "G3D READ FAILED $M"; exit 1; }; done
$PY $G/geo_g3d.py stage=analyze || { echo "G3D ANALYZE FAILED"; exit 1; }
echo "G3D DONE $(date)"
[ -f /home/arya/geodistill/results/geo_e3_thr.json ] || $PY $G/geo_e3.py stage=thr || { echo "E3 THR FAILED"; exit 1; }
$PY $G/geo_e3.py stage=run arm=geo test=1 || { echo "E3 SMOKE FAILED"; exit 1; }
echo "E3 SMOKE PASSED $(date)"
for A in geo own verdict random shuf nogate; do $PY $G/geo_e3.py stage=run arm=$A || { echo "E3 RUN FAILED $A"; exit 1; }; echo "E3 ARM DONE $A $(date)"; done
$PY $G/geo_e3.py stage=analyze || { echo "E3 ANALYZE FAILED"; exit 1; }
echo "E3 DONE $(date)"
