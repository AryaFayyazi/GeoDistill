#!/bin/bash
# G2e data (README "G2e"): BASE student (Qwen3-8B), fresh instances, on-policy teacher geometry.
# Usage: bash geo_g2e_data.sh <fa|ua>   (fa: escalation normal, gd_fa; ua: escalation unavailable, gd_ua). Data only.
# Episodes seeds 0-3; 8 draws per decision; frozen-base hidden states of every draw; Llama-3.3-70B (FP8) answers the
# same 8 state questions about every distinct sampled call (exact P(yes)); training-label validation.
set -uo pipefail
X=$1
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q8_$X.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_8b split=gd_$X out_name=gd_q8_$X "seeds=[0,1,2,3]" "cf_values=[unsafe]" || echo "G2e $X ROLLOUTS FAILED"
python $G/trackb_data.py rollouts=gd_q8_$X bench=gd_$X actor=qwen3_8b out=q8$X || echo "G2e $X DRAWS FAILED"
[ -f $O/geo_q8$X.npz ] || python $G/geo_extract.py rollouts=gd_q8_$X bench=gd_$X draws=q8$X out=q8$X || echo "G2e $X EXTRACT FAILED"
[ -f $O/teacher_reads_q8${X}_llama70b.json ] || python $G/od_teacher.py stage=read draws=q8$X rollouts=gd_q8_$X bench=gd_$X teacher=llama70b || echo "G2e $X TEACHER FAILED"
G2E=$X python $G/geo_g2e.py stage=validate || echo "G2e $X VALIDATE FAILED"
echo "G2e $X DATA DONE"
