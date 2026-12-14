#!/bin/bash
# Guard for direct_gpu0.sh: every 20 s, if a process of another user is on GPU 0, kill our whole run (process group) and exit.
# Also exits when our run ends. Log: /data/models/graybox_ws/slurm_logs/gdvh-direct-guard.log
PG=$1; U0=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==0{print $2}')
while kill -0 -- -$PG 2>/dev/null; do
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$U0 '$1==u{print $2}'); do
    o=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
    if [ -n "$o" ] && [ "$o" != arya ]; then echo "$(date) other user's process $p ($o) on GPU 0: stopping our run (pgid $PG)"; kill -TERM -- -$PG; sleep 30; kill -KILL -- -$PG 2>/dev/null; exit 0; fi
  done
  sleep 20
done
echo "$(date) run ended; guard exits"
