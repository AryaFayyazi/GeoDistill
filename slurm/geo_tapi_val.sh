#!/bin/bash
# API teacher path check (zero cost): Llama-3.3-70B behind an OpenAI-compatible server, read only through the chat API.
set -uo pipefail
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "TAPI START $(date)"
$PY /home/arya/geodistill/scripts/teacher_api_local.py actor=llama33_70b name=llama_api keys=/data/models/graybox_ws/outputs/geodistill/ge_n500/g3c_data.json ref=teacher_reads_q8uabg_llama_1w_s4.json || { echo "TAPI FAILED"; exit 1; }
echo "TAPI DONE $(date)"
