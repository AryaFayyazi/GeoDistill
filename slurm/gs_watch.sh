#!/bin/bash
# CPU watcher (detached): run the locked GS analysis after WF analysis job 5635 leaves the queue.
until ! squeue -j 5635 -h 2>/dev/null | grep -q .; do sleep 1200; done
cd /home/arya/geodistill/scripts
echo "GS watcher fired $(date)"
[ -s /home/arya/geodistill/results/geo_wf.json ] || { echo "no geo_wf.json; GS not run"; exit 1; }
HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts \
  /data/models/cape_ws/venv/bin/python geo_gs.py split=gd_wf
echo "GS exit $? $(date)"
