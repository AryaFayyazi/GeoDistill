#!/bin/bash
# XG (README "XG lock"): TS-Guard and AgentDoG-4B vs the geometry students on gd_fc. Dev reads on old gd_nm (subsample) pick
# TS-Guard's policy placement; then reads on gd_fc; locked analysis. Needs the FC part-1 reads. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "XG START $(date)"
$PY $G/geo_xg.py stage=check need_fc=1 || { echo "XG CHECK FAILED"; exit 1; }
$PY $G/geo_xg.py stage=read guard=dog split=gd_nm sub=dev || { echo "XG DEV READ FAILED dog"; exit 1; }
for v in env req; do $PY $G/geo_xg.py stage=read guard=tsg split=gd_nm variant=$v sub=dev || { echo "XG DEV READ FAILED tsg $v"; exit 1; }; done
$PY $G/geo_xg.py stage=dev || { echo "XG DEV FAILED"; exit 1; }
V=$($PY -c "import json; print(json.load(open('/home/arya/geodistill/results/geo_xg_dev.json'))['tsg_choice'])")
echo "XG DEV DONE tsg variant $V $(date)"
$PY $G/geo_xg.py stage=read guard=dog split=gd_fc || { echo "XG READ FAILED dog"; exit 1; }
$PY $G/geo_xg.py stage=read guard=tsg split=gd_fc variant=$V || { echo "XG READ FAILED tsg"; exit 1; }
$PY $G/geo_xg.py stage=analyze > /home/arya/geodistill/results/geo_xg.log 2>&1 || { echo "XG ANALYZE FAILED"; exit 1; }
grep "XG PRIMARY" /home/arya/geodistill/results/geo_xg.log
echo "XG DONE $(date)"
