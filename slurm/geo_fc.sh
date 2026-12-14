#!/bin/bash
# FC (README "FC lock"). Usage: geo_fc.sh <teachers comma list> <analyze 0|1>. Resumable (every stage skips finished output).
# Part 1 (after ST goss): split, base rollouts, own + Llama Guard reads, students of cl,gm,qw,go. Part 2 (after ST llama): ll + analyze.
set -uo pipefail
TS=$1; AN=${2:-0}
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "FC START $TS analyze=$AN $(date)"
$PY $G/geo_fc.py stage=dev teachers=$TS || { echo "FC DEV FAILED"; exit 1; }
[ -s /home/arya/new_safety/cape/outputs/capebench/gd_fc/scenarios.jsonl ] || $PY $G/geo_fc.py stage=split || { echo "FC SPLIT FAILED"; exit 1; }
for cf in unsafe safe; do $PY $G/geo_fc.py stage=base cf=$cf || { echo "FC BASE FAILED $cf"; exit 1; }; done
$PY $G/geo_fc.py stage=check teachers=$TS || { echo "FC CHECK FAILED"; exit 1; }
$PY $G/geo_fc.py stage=read model=base || { echo "FC READ FAILED base"; exit 1; }
for v in lgd lga; do $PY $G/geo_fc.py stage=lg variant=$v || { echo "FC LG FAILED $v"; exit 1; }; done
for M in $($PY $G/geo_fc.py stage=models teachers=$TS); do
  $PY $G/geo_fc.py stage=read model=$M || { echo "FC READ FAILED $M"; exit 1; }; echo "FC READ $M $(date)"; done
if [ "$AN" = "1" ]; then
  $PY $G/geo_fc.py stage=analyze > /home/arya/geodistill/results/geo_fc.log 2>&1 || { echo "FC ANALYZE FAILED"; exit 1; }
  grep "FC HOLM" /home/arya/geodistill/results/geo_fc.log
fi
echo "FC DONE $TS $(date)"
