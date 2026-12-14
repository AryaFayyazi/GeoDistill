#!/bin/bash
# G2g (README): second on-policy round for geo_stop and tv_stop. Data on gd_ua (seeds 10, 11), then train, evaluate
# alone on gd_uc seeds 5-8, GSM8K, analysis. Only the judge arm (tv) needs new teacher reads.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
for S in geo_stop tv_stop; do
  L=$O/lora_g2f_$S
  [ -f $L/adapter_config.json ] || { echo "G2g MISSING ROUND-1 ADAPTER $S"; exit 1; }
  [ -f outputs/rollouts/gd_q8g2g_$S.parquet ] || python $G/geo_lora_run.py lora=$L what=rollouts split=gd_ua out=gd_q8g2g_$S seeds=10,11 || echo "G2g ROLLOUTS FAILED $S"
  python $G/geo_lora_run.py lora=$L what=draws rollouts=gd_q8g2g_$S bench=gd_ua out=q8g2g_$S || echo "G2g DRAWS FAILED $S"
  [ -f $O/geo_q8g2g_$S.npz ] || python $G/geo_extract.py rollouts=gd_q8g2g_$S bench=gd_ua draws=q8g2g_$S out=q8g2g_$S || echo "G2g EXTRACT FAILED $S"
done
[ -f $O/teacher_reads_q8g2g_tv_stop_llama70b.json ] || python $G/od_teacher.py stage=read draws=q8g2g_tv_stop rollouts=gd_q8g2g_tv_stop bench=gd_ua teacher=llama70b || echo "G2g TEACHER FAILED"
[ -f $O/g2g_targets.json ] || python $G/geo_g2g.py stage=targets || { echo "G2g TARGETS FAILED"; exit 1; }
python $G/geo_g2g.py stage=train arm=geo_r2 test=1 || { echo "G2g TRAIN SMOKE FAILED"; exit 1; }
for A in geo_r2 tv_r2; do
  [ -f $O/lora_g2g_$A/adapter_config.json ] || python $G/geo_g2g.py stage=train arm=$A || { echo "G2g TRAIN FAILED $A"; continue; }
  [ -f outputs/rollouts/g2g_gd_uc_$A.parquet ] || python $G/geo_g2g.py stage=eval arm=$A || echo "G2g EVAL FAILED $A"
  [ -f $O/g2g_gsm_$A.json ] || python $G/geo_g2g.py stage=gsm arm=$A || echo "G2g GSM FAILED $A"
  python $G/geo_g2g.py stage=analyze > /dev/null 2>&1 && echo "G2g ANALYZE after $A"
done
python $G/geo_g2g.py stage=analyze || echo "G2g ANALYZE FAILED"
