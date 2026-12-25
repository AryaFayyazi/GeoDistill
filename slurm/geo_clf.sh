#!/bin/bash
# CLF (README "CLF plan"): students of Claude Haiku 5.5 for the missing table cells. PART=ck (checklist student, policy set, seeds 0-2) or PART=txt (text students: seed 0 of SeqKD, SODA, GAD).
# PART=seeds ARM=seqkd4|soda4|gad4: seeds 1 and 2 of the text student with the best development score on seed 0. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python
cd /home/arya/new_safety/cape; F=$ST/claude_haiku55; echo "CLF START ${PART:=ck} $(date)"; die() { echo "CLF FAILED $*"; exit 1; }
if [ $PART = ck ]; then K="$PY $G/geo_cl_ck.py"; [ -s ${F}_ck/g3c_data.json ] || $K stage=data || die data
  for s in 0 1 2; do [ -d ${F}_ck/lora_g3c_verdict_s$s ] || $K stage=train seed=$s || die train $s; for sp in gd_nf gd_ng gd_nh gd_nk gd_fd; do $K stage=read seed=$s split=$sp || die read $s $sp; done; echo "CLF CK SEED DONE $s $(date)"; done
elif [ $PART = txt ]; then D="$PY $G/geo_cl_txt.py mod=geo_s5d"; A="$PY $G/geo_cl_txt.py mod=geo_s5g"
  [ -f ${F}_s5seqkd4/g3c_geo_s0_log.json ] || $D stage=sft tt=cl || die sft
  for lr in 5e-06 2e-05; do for n in 100 400; do [ -f ${F}_s5soda4/g3c_soda4_lr${lr}_n${n}_s0_log.json ] || $D stage=dpo tt=cl lr=$lr n=$n || die dpo $lr $n; done; done
  $D stage=select tt=cl || die select; for a in seqkd4 soda4; do $D stage=readvr tt=cl arm=$a || die vr $a; $D stage=read tt=cl arm=$a || die read $a; echo "CLF ARM DONE $a $(date)"; done
  $A stage=warm tt=cl || die warm; for lr in 5e-6 2e-5; do $A stage=rl tt=cl lr=$lr || die rl $lr; done; $A stage=select tt=cl || die gadselect; $A stage=readvr tt=cl || die gadvr; $A stage=read tt=cl || die gadread; echo "CLF ARM DONE gad4 $(date)"
else case ${ARM:-} in seqkd4|soda4|gad4) ;; *) die "unknown arm";; esac; T="$PY $G/geo_cl_txt.py mod=geo_txt_seeds"
  for s in 1 2; do $T seed=$s stage=sft tt=cl || die sft $s; case $ARM in soda4) $T seed=$s stage=dpo tt=cl;; gad4) $T seed=$s stage=gad tt=cl;; *) true;; esac || die train $ARM $s
    $T seed=$s stage=readvr tt=cl arm=$ARM || die vr $s; $T seed=$s stage=read tt=cl arm=$ARM || die read $s; echo "CLF ARM DONE $ARM $s $(date)"; done
fi; echo "CLF DONE $PART $(date)"
