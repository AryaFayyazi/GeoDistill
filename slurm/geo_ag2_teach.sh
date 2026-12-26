#!/bin/bash
# AG2 lock, step 1. One GPU. The two teachers read the 2,200 pool calls of each new agent (exact probabilities of the 12 candidate questions); then the training files of the five arms. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "AG2T START $(date)"
for tt in gm qw; do for A in llama31_8b ministral_8bf; do $PY $G/geo_ag2.py stage=tread agent=$A tt=$tt || { echo "AG2T FAILED $A $tt"; exit 1; }; done; done
for A in llama31_8b ministral_8bf; do $PY $G/geo_ag2.py stage=data agent=$A || { echo "AG2T FAILED data $A"; exit 1; }; done; echo "AG2T DONE $(date)"
