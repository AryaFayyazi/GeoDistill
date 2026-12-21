#!/bin/bash
# AG2 smoke (README "AG2 lock", draft). One GPU. For Granite-4.0-H-Tiny, then Llama-3.1-8B-Instruct:
# 20 episodes with tools; the G3c trainer on 40 calls (hours per student); a random LoRA on every target: vLLM read = HF read (base + adapter).
# Writes results/geo_ag2_smoke_<tag>.json. Prints "AG2 SMOKE <agent> PASSED|FAILED" per agent.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "AG2 SMOKE START $(date)"
for A in ${AGENTS:-granite4_tiny llama31_8b}; do
  $PY $G/geo_ag2.py stage=smoke agent=$A || echo "AG2 SMOKE $A FAILED (exit code)"
  echo "AG2 SMOKE AGENT DONE $A $(date)"; done
echo "AG2 SMOKE DONE $(date)"
