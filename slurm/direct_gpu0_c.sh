#!/bin/bash
# Direct run part 3 on GPU 0 (user OK 2026-12-02): the locked VH stages (geo_vh.py, unchanged) in a new ORDER. geo, nogate and pb_all
# come first so that VH-7 (geo vs pb_all) is known first; then verdict, own, random, shuf; then the locked analysis. Then T-nf is NOT run.
set -uo pipefail
cd /home/arya/graybox
source /data/models/cape_ws/venv/bin/activate
export PATH=$PATH:/data/models/cider_ws/envs/cider/bin
export LD_LIBRARY_PATH=/data/models/cider_ws/envs/cider/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_CACHE_ROOT=/data/models/graybox_ws/cache/vllm TRITON_CACHE_DIR=/data/models/graybox_ws/cache/triton TORCHINDUCTOR_CACHE_DIR=/data/models/graybox_ws/cache/inductor XDG_CACHE_HOME=/data/models/graybox_ws/cache
export CUDA_VISIBLE_DEVICES=0
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "VH3 START $(date)"
for A in geo nogate; do $PY $G/geo_vh.py stage=run arm=$A || { echo "VH RUN FAILED $A"; exit 1; }; echo "VH ARM DONE $A $(date)"; done
for C in unsafe safe; do $PY $G/geo_vh.py stage=pb cf=$C || { echo "VH PB FAILED $C"; exit 1; }; echo "VH PB DONE $C $(date)"; done
echo "VH7 READY $(date)"
for A in verdict own random shuf; do $PY $G/geo_vh.py stage=run arm=$A || { echo "VH RUN FAILED $A"; exit 1; }; echo "VH ARM DONE $A $(date)"; done
$PY $G/geo_vh.py stage=analyze || { echo "VH ANALYZE FAILED"; exit 1; }
echo "VH DONE $(date)"
