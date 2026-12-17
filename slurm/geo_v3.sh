#!/bin/bash
# V3 students (README "V3 student smoke test"). Starts only if the question screen says GO. Used data. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; RS=/home/arya/geodistill/results
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
cd /home/arya/new_safety/cape; echo "V3T START $(date)"
[ -f $RS/geo_v3_screen.json ] || { echo "V3T FAILED no screen result"; exit 1; }
$PY -c "import json,sys; sys.exit(0 if json.load(open('$RS/geo_v3_screen.json'))['GO'] else 3)"; rc=$?
[ $rc = 3 ] && { echo "V3T screen says NO GO: no student is trained"; echo "V3T DONE $(date)"; exit 0; }; [ $rc = 0 ] || { echo "V3T FAILED screen file"; exit 1; }
tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; tg() { [ $1 = g3 ] && echo geo || echo verdict; }
tr1() { [ -d $ST/$(tn $1)_$2/lora_g3c_$(tg $2)_s$3 ] || $PY $G/geo_v3.py stage=train tt=$1 arm=$2 seed=$3; }
run() { # scope seeds...
  local SC=$1; shift
  for T in gemma4_1w q38_1w; do $PY $G/geo_v3.py stage=tread teacher=$T scope=$SC || { echo "V3T TREAD FAILED $T"; exit 1; }; echo "V3T TREAD DONE $T $SC $(date)"; done
  $PY $G/geo_v3.py stage=data scope=$SC || { echo "V3T DATA FAILED"; exit 1; }
  [ $SC = s0 ] && for A in g3 t3 o3; do $PY $G/geo_v3.py stage=train tt=gm arm=$A seed=0 test=1 || { echo "V3T TRAINTEST FAILED $A"; exit 1; }; done
  for s in $*; do
    ( tr1 gm g3 $s ) & P1=$!; ( tr1 qw g3 $s ) & P2=$!; ( tr1 gm t3 $s && tr1 qw t3 $s && tr1 gm o3 $s && tr1 qw o3 $s ) & P3=$!
    BAD=0; for P in $P1 $P2 $P3; do wait $P || BAD=1; done
    [ $BAD = 1 ] && for TT in gm qw; do for A in g3 t3 o3; do tr1 $TT $A $s || { echo "V3T TRAIN FAILED $TT $A $s"; exit 1; }; done; done
    echo "V3T TRAIN DONE s$s $(date)"
    for TT in gm qw; do for A in g3 t3 o3; do for sp in gd_fd gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_v3.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "V3T READ FAILED $TT $A $s $sp"; exit 1; }; done; done; done; echo "V3T READ DONE s$s $(date)"
  done; }
run s0 0
$PY $G/geo_v3.py stage=analyze seeds=0 || { echo "V3T ANALYZE FAILED"; exit 1; }; echo "V3T SMOKE RESULT $(date)"
$PY -c "import json,sys; d=json.load(open('$RS/geo_v3_s0.json')); sys.exit(0 if d['GO_g3'] or d['GO_t3'] else 3)" || { echo "V3T smoke NO GO: stop"; echo "V3T DONE $(date)"; exit 0; }
run all 1 2
$PY $G/geo_v3.py stage=analyze seeds=0,1,2 || { echo "V3T ANALYZE FAILED"; exit 1; }
echo "V3T DONE $(date)"
