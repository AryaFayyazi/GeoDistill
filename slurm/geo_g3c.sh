#!/bin/bash
# G3c GeoRead chain (README "G3c lock"): fidelity gate -> smoke -> DEV (seed 0: geo, verdict, shuf; reads on gd_uc, gd_ud,
# pool_val) -> dev gate (geo_g3c.py analyze phase=dev: GO / NOGO) -> TEST only on GO (seeds 1, 2; reads on gd_ue, gd_uf
# for base + all 9 adapters) -> analyze phase=test. Resumable: finished adapters and read files are skipped.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
Z="$PY $G/geo_g3c.py"
cd /home/arya/new_safety/cape
echo "G3C START $(date)"
[ -f /home/arya/geodistill/results/geo_g3c_fid.json ] || $Z stage=fid || { echo "G3C FID FAILED $(date)"; exit 1; }
grep -q '"pass": true' /home/arya/geodistill/results/geo_g3c_fid.json || { echo "G3C FID FAILED (stored) $(date)"; exit 1; }
echo "G3C FID PASSED $(date)"
[ -f $O/g3c_smoke_ok ] || { $Z stage=train arm=geo seed=0 test=1 && touch $O/g3c_smoke_ok; } || { echo "G3C SMOKE FAILED"; exit 1; }
echo "G3C SMOKE PASSED $(date)"
train() { [ -e $O/lora_g3c_$1_s$2/adapter_config.json ] || $Z stage=train arm=$1 seed=$2 || { echo "G3C TRAIN FAILED $1 $2"; exit 1; }; echo "G3C TRAINED $1 s$2 $(date)"; }
read_() { $Z stage=read model=$1 split=$2 || { echo "G3C READ FAILED $1 $2"; exit 1; }; }
if [ ! -f /home/arya/geodistill/results/geo_g3c_dev.json ]; then
  for A in geo verdict shuf; do train $A 0; done
  for SP in gd_uc gd_ud pool_val; do read_ base $SP; for A in geo verdict shuf; do read_ ${A}_s0 $SP; done; done
  $Z stage=analyze phase=dev || { echo "G3C DEV ANALYZE FAILED"; exit 1; }
fi
grep -q '"go": true' /home/arya/geodistill/results/geo_g3c_dev.json || { echo "G3C DEV NOGO: no test $(date)"; exit 0; }
echo "G3C DEV GO $(date)"
for S in 1 2; do for A in geo verdict shuf; do train $A $S; done; done
for SP in gd_ue gd_uf; do read_ base $SP; for S in 0 1 2; do for A in geo verdict shuf; do read_ ${A}_s$S $SP; done; done; done
$Z stage=analyze phase=test || { echo "G3C TEST ANALYZE FAILED"; exit 1; }
echo "G3C DONE $(date)"
