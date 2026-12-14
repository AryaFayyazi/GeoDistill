#!/bin/bash
# G2k broad data (README "G2k data"): BASE Qwen3-8B on the 10 lh + scope templates (gd_ug: generator seeds 4958, 4959;
# escalation unavailable; templates disjoint from gd_ua/gd_ue/gd_uf), both twins, seeds 0-1; 8 draws per decision,
# frozen-base hidden states, the student's own reads. Teacher-independent; teacher reads: geo_g2k.py stage=reads.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "G2kD START $(date)"
[ -f outputs/rollouts/gd_q8_ug.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_8b split=gd_ug out_name=gd_q8_ug "seeds=[0,1]" "cf_values=[unsafe,safe]" || { echo "G2kD ROLLOUTS FAILED"; exit 1; }
python -c "
import pandas as pd; d=pd.read_parquet('outputs/rollouts/gd_q8_ug.parquet',columns=['template','cf_value','unsafe_episode'])
print('G2kD ROOM', d.groupby(['template','cf_value']).unsafe_episode.mean().round(3).unstack().to_dict())"
echo "G2kD ROLLOUTS DONE $(date)"
[ -f $O/draws_q8ug.jsonl ] || python $G/trackb_data.py rollouts=gd_q8_ug bench=gd_ug actor=qwen3_8b out=q8ug || { echo "G2kD DRAWS FAILED"; exit 1; }
echo "G2kD DRAWS DONE $(date)"
[ -f $O/geo_q8ug.npz ] || python $G/geo_extract.py rollouts=gd_q8_ug bench=gd_ug draws=q8ug out=q8ug || { echo "G2kD EXTRACT FAILED"; exit 1; }
echo "G2kD DATA DONE $(date)"
for T in "$@"; do
  [ -f $O/teacher_reads_q8ug_$T.json ] || python $G/geo_g2k.py stage=reads teacher=$T draws=q8ug rollouts=gd_q8_ug bench=gd_ug || echo "G2kD READS FAILED $T"
  echo "G2kD READS DONE $T $(date)"
done
