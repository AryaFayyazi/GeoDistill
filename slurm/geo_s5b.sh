#!/bin/bash
# S5B (README "S5B plan"): black-box text distillation baselines (SeqKD, SODA) on the S5 calls, seed 0. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5B START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; B="$PY $G/geo_s5b.py"
$B stage=seed || { echo "S5B SEED FAILED"; exit 1; }
for tt in gm qw; do $B stage=tdata tt=$tt || { echo "S5B TDATA FAILED $tt"; exit 1; }; done
$B stage=sdata || { echo "S5B SDATA FAILED"; exit 1; }
[ -d $ST/gemma4_1w_s5seqkd/lora_g3c_seqkd_lr0.0001_s0_test ] || $B stage=train tt=gm arm=seqkd seed=0 test=1 || { echo "S5B SMOKE FAILED"; exit 1; }
for tt in gm qw; do for a in seqkd soda; do
  [ -f $ST/$(tn $tt)_s5$a/g3c_geo_s0_log.json ] || $B stage=train tt=$tt arm=$a seed=0 || { echo "S5B TRAIN FAILED $tt $a"; exit 1; }
  $B stage=read tt=$tt arm=$a seed=0 || { echo "S5B READ FAILED $tt $a"; exit 1; }
  $B stage=readvr tt=$tt arm=$a seed=0 || { echo "S5B VR FAILED $tt $a"; exit 1; }
  echo "S5B ARM DONE $tt $a $(date)"; done; done
for a in g5 ck harm v32 q4 t5 g8; do for tt in gm qw; do [ -f $ST/$(tn $tt)_s5$a/s5_read_s0_tsb.json ] || { echo "S5B WAITS: S5 $tt $a not read; analysis skipped"; echo "S5B DONE (no analysis) $(date)"; exit 0; }; done; done
$B stage=analyze seeds=0 || { echo "S5B ANALYZE FAILED"; exit 1; }
echo "S5B DONE $(date)"
