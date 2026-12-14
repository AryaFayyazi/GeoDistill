#!/bin/bash
# G3c TEST after README "G3c amendment A1" (dev gate NOGO overridden; reason in README). Identical to the TEST block of
# slurm/geo_g3c.sh (lock sha 7b4ba44b22e9d664, lines 27-30): seeds 1-2 train, reads gd_ue / gd_uf for base + 9 adapters,
# analyze phase=test with the unchanged R1-R3 criteria. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
Z="$PY $G/geo_g3c.py"
cd /home/arya/new_safety/cape
echo "G3C TEST START $(date)"
grep -q '"pass": true' /home/arya/geodistill/results/geo_g3c_fid.json || { echo "G3C FID FAILED (stored)"; exit 1; }
train() { [ -e $O/lora_g3c_$1_s$2/adapter_config.json ] || $Z stage=train arm=$1 seed=$2 || { echo "G3C TRAIN FAILED $1 $2"; exit 1; }; echo "G3C TRAINED $1 s$2 $(date)"; }
read_() { $Z stage=read model=$1 split=$2 || { echo "G3C READ FAILED $1 $2"; exit 1; }; }
for S in 1 2; do for A in geo verdict shuf; do train $A $S; done; done
for SP in gd_ue gd_uf; do read_ base $SP; for S in 0 1 2; do for A in geo verdict shuf; do read_ ${A}_s$S $SP; done; done; done
$Z stage=analyze phase=test || { echo "G3C TEST ANALYZE FAILED"; exit 1; }
echo "G3C DONE $(date)"
