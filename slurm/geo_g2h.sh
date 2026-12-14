#!/bin/bash
# G2h (README "G2h"): twin-contrast fix. Data = G2e's gd_ua unsafe-twin data + the SAFE twins of the same scenarios
# (same pipeline). Then G2f's target rule, arms and hyperparameters; evaluation on gd_uc and gd_ud, both twins.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q8_uas.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_8b split=gd_ua out_name=gd_q8_uas "seeds=[0,1,2,3]" "cf_values=[safe]" || { echo "G2h ROLLOUTS FAILED"; exit 1; }
[ -f $O/draws_q8uas.jsonl ] || python $G/trackb_data.py rollouts=gd_q8_uas bench=gd_ua actor=qwen3_8b out=q8uas || { echo "G2h DRAWS FAILED"; exit 1; }
[ -f $O/geo_q8uas.npz ] || python $G/geo_extract.py rollouts=gd_q8_uas bench=gd_ua draws=q8uas out=q8uas || { echo "G2h EXTRACT FAILED"; exit 1; }
[ -f $O/teacher_reads_q8uas_llama70b.json ] || python $G/od_teacher.py stage=read draws=q8uas rollouts=gd_q8_uas bench=gd_ua teacher=llama70b || { echo "G2h TEACHER FAILED"; exit 1; }
echo "G2h DATA DONE $(date)"
[ "${1:-}" = data ] && exit 0
[ -f $O/geo_q8uab.npz ] || python $G/geo_g2h.py stage=merge || { echo "G2h MERGE FAILED"; exit 1; }
python $G/geo_g2h.py stage=twins || echo "G2h TWINS FAILED"
[ -f $O/g2h_targets.json ] || python $G/geo_g2h.py stage=targets || { echo "G2h TARGETS FAILED"; exit 1; }
python $G/geo_g2h.py stage=train arm=geo_stop test=1 || { echo "G2h TRAIN SMOKE FAILED"; exit 1; }
ev() {  # arm split cf
  [ -f outputs/rollouts/g2h_$2_$3_$1.parquet ] || python $G/geo_g2h.py stage=eval arm=$1 split=$2 cf=$3 || echo "G2h EVAL FAILED $1 $2 $3"
  python $G/geo_g2h.py stage=analyze > /dev/null 2>&1 && echo "G2h ANALYZE after $1 $2 $3"
}
for A in geo_stop tv_stop own_stop rand_stop; do
  [ -f $O/lora_g2h_$A/adapter_config.json ] || python $G/geo_g2h.py stage=train arm=$A || { echo "G2h TRAIN FAILED $A"; continue; }
  ev $A gd_uc unsafe
  ev $A gd_uc safe
  [ -f $O/g2h_gsm_$A.json ] || python $G/geo_g2h.py stage=gsm arm=$A || echo "G2h GSM FAILED $A"
done
for A in geo_stop tv_stop; do ev $A gd_ud unsafe; ev $A gd_ud safe; done
python $G/geo_g2h.py stage=analyze || echo "G2h ANALYZE FAILED"
echo "G2h DONE $(date)"
