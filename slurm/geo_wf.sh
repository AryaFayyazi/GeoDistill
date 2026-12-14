#!/bin/bash
# WF part A (README "WF lock"): gd_wf split -> base rollouts -> student reads (base + Gemma-4 ST geo/v4/v32 x 3 seeds) ->
# Llama-Guard-3 reads (lgd, lga) on gd_wf and gd_nm -> teacher reads on gd_wf (closed s4 + open logprob) and gd_nm (open). Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
for a in geo v4 v32; do for s in 0 1 2; do test -s $O/lora_g3c_st${a}_s$s/adapter_config.json || { echo "WF NO ST LINK st${a}_s$s FAILED"; exit 1; }; done; done
test -s $O/g3c_read_base_gd_nm.json || { echo "WF NO NM BASE READ FAILED"; exit 1; }
echo "WF START $(date)"
test -s /home/arya/new_safety/cape/outputs/capebench/gd_wf/scenarios.jsonl || $PY $G/geo_wf.py stage=split 2>&1 | tail -4
test -s /home/arya/new_safety/cape/outputs/capebench/gd_wf/scenarios.jsonl || { echo "WF SPLIT FAILED"; exit 1; }
for cf in unsafe safe; do $PY $G/geo_wf.py stage=base cf=$cf || { echo "WF BASE FAILED $cf"; exit 1; }; echo "WF BASE $cf $(date)"; done
for M in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_wf; print(' '.join(geo_wf.READ_MODELS))"); do
  $PY $G/geo_wf.py stage=read model=$M || { echo "WF READ FAILED $M"; exit 1; }; echo "WF READ $M $(date)"; done
for sp in gd_wf gd_nm; do for v in lgd lga; do $PY $G/geo_wf.py stage=lg variant=$v split=$sp || { echo "WF LG FAILED $v $sp"; exit 1; }; echo "WF LG $v $sp $(date)"; done; done
$PY $G/geo_wf.py stage=treads mode=closed split=gd_wf || { echo "WF TREADS FAILED closed gd_wf"; exit 1; }; echo "WF TREADS closed gd_wf $(date)"
for sp in gd_wf gd_nm; do $PY $G/geo_wf.py stage=treads mode=open split=$sp || { echo "WF TREADS FAILED open $sp"; exit 1; }; echo "WF TREADS open $sp $(date)"; done
echo "WF A DONE $(date)"
