#!/bin/bash
# CLF (README "CLF plan"): seeds 1 and 2 of the GAD student of Claude Haiku 5.5 on a 48 GB card. The steps of geo_clf.sh PART=seeds ARM=gad4, with the low-memory discriminator. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python
cd /home/arya/new_safety/cape; echo "CLF START seeds gad4 $(date)"; die() { echo "CLF FAILED $*"; exit 1; }; T="$PY $G/geo_txt_seeds_lowmem.py"
$T mod=dry || die dry
for s in 1 2; do $T seed=$s stage=sft tt=cl || die sft $s; $T seed=$s stage=gad tt=cl || die gad $s; $T seed=$s stage=readvr tt=cl arm=gad4 || die vr $s; $T seed=$s stage=read tt=cl arm=gad4 || die read $s; echo "CLF ARM DONE gad4 $s $(date)"; done
echo "CLF DONE seeds $(date)"
