#!/bin/bash
set -uo pipefail
cd /home/arya/new_safety/cape
python scripts/20_server_rollouts.py actor=qwen3_32b split=core24b out_name=gd_q32_smoke111 limit=111 "seeds=[0]" "cf_values=[unsafe]" || echo "P0 SMOKE FAILED"
