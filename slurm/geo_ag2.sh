#!/bin/bash
# AG2 + OPA (README "AG2 lock", draft). One GPU. Resumable: finished parts are skipped.
# PART=agent AGENT=llama31_8b|ministral_8bf : rollouts (pool + development), pool, teacher reads, data, 5 arms x 2 teachers x seeds, own read, analysis.
# PART=opa : for each of the 3 agents, GeoOPD on the calls of the other agent (OPA), reads, and the OPA result. Needs PART=agent done for both new agents.
# The final-test parts (roll part=fe, finread, fintest) are NOT here: they run only after the FIN result.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
R=/home/arya/geodistill/results; cd /home/arya/new_safety/cape; SEEDS=${SEEDS:-0 1 2}; SC=$(echo $SEEDS | tr ' ' ,)
tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }
tg() { case $1 in qwen3_8b) echo q8;; llama31_8b) echo ll;; ministral_8bf) echo mi;; esac; }
src() { case $1 in qwen3_8b) echo llama31_8b;; llama31_8b) echo ministral_8bf;; ministral_8bf) echo qwen3_8b;; esac; }
dir() { if [ $1 = qwen3_8b ] && [ -z "${3:-}" ]; then echo $ST/$(tn $2)_s5${4:-g5}; else echo $ST/$(tn $2)_ag2$(tg $1)${3:+_from$(tg $3)}_s5${4:-g5}; fi; }
ga() { $PY $G/geo_ag2.py "$@"; }
echo "AG2 START ${PART:-agent} ${AGENT:-} $(date)"
if [ "${PART:-agent}" = agent ]; then
  A=$AGENT; T=$(tg $A); [ -n "$T" ] && [ $A != qwen3_8b ] || { echo "AG2 FAILED bad AGENT=$A"; exit 1; }
  grep -q '"PASS": true' $R/geo_ag2_smoke3_$T.json 2>/dev/null || { echo "AG2 FAILED $A: no passed smoke (run slurm/geo_ag2_smoke.sh)"; exit 1; }
  ga stage=roll agent=$A part=pool || { echo "AG2 ROLL FAILED $A pool"; exit 1; }
  ga stage=merge agent=$A || { echo "AG2 MERGE FAILED $A"; exit 1; }
  [ -f /data/models/graybox_ws/outputs/geodistill/ag2/${T}_pool.json ] || ga stage=pool agent=$A || { echo "AG2 POOL FAILED $A"; exit 1; }
  ga stage=roll agent=$A part=dev || { echo "AG2 ROLL FAILED $A dev"; exit 1; }
  for tt in gm qw; do ga stage=tread agent=$A tt=$tt || { echo "AG2 TREAD FAILED $A $tt"; exit 1; }; done
  [ -f $(dir $A qw v32)/g3c_data.json ] || ga stage=data agent=$A || { echo "AG2 DATA FAILED $A"; exit 1; }
  ga stage=read agent=$A tt=own || { echo "AG2 READ FAILED $A own"; exit 1; }
  for s in $SEEDS; do for a in g5 q4 ck harm v32; do for tt in gm qw; do
    [ -f $(dir $A $tt "" $a)/g3c_geo_s${s}_log.json ] || ga stage=train agent=$A tt=$tt arm=$a seed=$s || { echo "AG2 TRAIN FAILED $A $tt $a $s"; exit 1; }
    ga stage=read agent=$A tt=$tt arm=$a seed=$s || { echo "AG2 READ FAILED $A $tt $a $s"; exit 1; }
    echo "AG2 ARM DONE $A $tt $a $s $(date)"; done; done; done
  ga stage=analyze agent=$A seeds=$SC || { echo "AG2 ANALYZE FAILED $A"; exit 1; }
  echo "AG2 AGENT DONE $A $(date)"
elif [ "$PART" = opa ]; then
  for A in qwen3_8b llama31_8b ministral_8bf; do
    for tt in gm qw; do [ -f $(dir $(src $A) $tt)/g3c_data.json ] || { echo "AG2 OPA FAILED: no GeoOPD data of $(src $A) $tt"; exit 1; }; done
    [ -f $(dir $A qw $(src $A))/g3c_data.json ] || ga stage=opadata agent=$A || { echo "AG2 OPADATA FAILED $A"; exit 1; }
    for s in $SEEDS; do for tt in gm qw; do
      [ -f $(dir $A $tt $(src $A))/g3c_geo_s${s}_log.json ] || ga stage=train agent=$A tt=$tt arm=g5x seed=$s || { echo "AG2 TRAIN FAILED $A $tt g5x $s"; exit 1; }
      ga stage=read agent=$A tt=$tt arm=g5x seed=$s || { echo "AG2 READ FAILED $A $tt g5x $s"; exit 1; }
      echo "AG2 OPA ARM DONE $A $tt $s $(date)"; done; done; done
  ga stage=opa seeds=$SC || { echo "AG2 OPA FAILED (analysis)"; exit 1; }
else echo "AG2 FAILED bad PART=$PART"; exit 1; fi
echo "AG2 DONE ${PART:-agent} ${AGENT:-} $(date)"
