#!/bin/bash
# AG2 parity, second version (docs in the script). One GPU.
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts; cd /home/arya/new_safety/cape
for A in ${AGENTS:-llama31_8b granite4_tiny}; do for s in vllm hf compare; do $PY -W ignore $G/geo_ag2_parity.py stage=$s agent=$A || echo "PARITY2 $A $s FAILED"; done; done; echo "PARITY2 DONE $(date)"
