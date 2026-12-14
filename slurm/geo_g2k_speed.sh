#!/bin/bash
# G2k engineering test: closed-mode read speed of the hybrid Qwen3.8 teacher, n=4, 300 calls, without / with expand.
set -e
cd /home/arya/new_safety/cape
PY=python
for X in 0 1; do
  echo "G2kS expand=$X start $(date)"
  $PY /home/arya/geodistill/scripts/geo_g2k.py stage=reads teacher=q38_1w_s4 limit=300 expand=$X tag=_speed$X
  echo "G2kS expand=$X end $(date)"
done
