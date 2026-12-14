#!/bin/bash
set -uo pipefail
python /home/arya/geodistill/scripts/trackb_data.py rollouts=gd_q32_smoke bench=core24b actor=qwen3_32b out=test limit=48 || echo "P1 TEST FAILED"
