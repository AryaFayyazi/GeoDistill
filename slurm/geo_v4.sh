#!/bin/bash
# V4 (README "V4 plan"). Used data only. One GPU. Resumable. Runs after the question screen has the answers of both teachers.
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill; ST=$O/st; PY=/data/models/cape_ws/venv/bin/python; RS=/home/arya/geodistill/results
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
cd /home/arya/new_safety/cape; echo "V4 START $(date)"
for T in gemma4_1w q38_1w; do [ -f $O/teacher_reads_v3screen_${T}_s32.json ] || { echo "V4 FAILED no screen answers of $T"; exit 1; }; done
[ -f $RS/geo_v4_set.json ] || $PY $G/geo_v4.py stage=select || { echo "V4 SELECT FAILED"; exit 1; }
go() { $PY -c "import json,sys; d=json.load(open('$RS/$1')); sys.exit(0 if any(d.get(k) for k in sys.argv[1:]) else 3)" ${@:2}; }
go geo_v4_set.json GO || { echo "V4 the set does not pass: no student is trained"; echo "V4 DONE $(date)"; exit 0; }
for T in gemma4_1w q38_1w; do $PY $G/geo_v4.py stage=ckread teacher=$T || { echo "V4 CKREAD FAILED $T"; exit 1; }; done
$PY $G/geo_v4.py stage=teacher || { echo "V4 TEACHER FAILED"; exit 1; }; echo "V4 TEACHER RESULT $(date)"
tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; tg() { [ $1 = g4 ] && echo geo || echo verdict; }
tr1() { [ -d $ST/$(tn $1)_$2/lora_g3c_$(tg $2)_s$3 ] || $PY $G/geo_v4.py stage=train tt=$1 arm=$2 seed=$3; }
run() { # scope seeds...
  local SC=$1; shift
  for T in gemma4_1w q38_1w; do $PY $G/geo_v4.py stage=tread teacher=$T scope=$SC || { echo "V4 TREAD FAILED $T"; exit 1; }; echo "V4 TREAD DONE $T $SC $(date)"; done
  $PY $G/geo_v4.py stage=data || { echo "V4 DATA FAILED"; exit 1; }
  [ $SC = s0 ] && for A in g4 t4 o4 c4; do $PY $G/geo_v4.py stage=train tt=gm arm=$A seed=0 test=1 || { echo "V4 TRAINTEST FAILED $A"; exit 1; }; done
  for s in $*; do
    ( tr1 gm g4 $s ) & P1=$!; ( tr1 qw g4 $s ) & P2=$!; ( tr1 gm t4 $s && tr1 qw t4 $s && tr1 gm o4 $s && tr1 qw o4 $s && tr1 gm c4 $s && tr1 qw c4 $s ) & P3=$!
    BAD=0; for P in $P1 $P2 $P3; do wait $P || BAD=1; done
    [ $BAD = 1 ] && for TT in gm qw; do for A in g4 t4 o4 c4; do tr1 $TT $A $s || { echo "V4 TRAIN FAILED $TT $A $s"; exit 1; }; done; done
    echo "V4 TRAIN DONE s$s $(date)"
    for TT in gm qw; do for A in g4 t4 o4 c4; do for sp in gd_fd gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_v4.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "V4 READ FAILED $TT $A $s $sp"; exit 1; }; done; done; done; echo "V4 READ DONE s$s $(date)"
  done; }
run s0 0
$PY $G/geo_v4.py stage=analyze seeds=0 || { echo "V4 ANALYZE FAILED"; exit 1; }; echo "V4 SMOKE RESULT $(date)"
go geo_v4_s0.json GO_g4 GO_t4 || { echo "V4 smoke NO GO: stop"; echo "V4 DONE $(date)"; exit 0; }
run all 1 2
$PY $G/geo_v4.py stage=analyze seeds=0,1,2 || { echo "V4 ANALYZE FAILED"; exit 1; }
echo "V4 DONE $(date)"
