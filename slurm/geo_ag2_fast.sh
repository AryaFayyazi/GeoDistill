#!/bin/bash
# check of the fast kernels for the Granite student (scripts/geo_ag2_fast.py). One GPU, minutes. MAMBA_SRC = folder with the unpacked mamba-ssm source.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
export MAMBA_SRC=${MAMBA_SRC:-/data/models/graybox_ws/mamba_src}; cd /home/arya/new_safety/cape; $PY -c "import triton, einops, packaging; print('triton', triton.__version__)"; $PY $G/geo_ag2_fast.py check || echo "AG2 FAST FAILED"; echo "AG2 FAST DONE $(date)"
