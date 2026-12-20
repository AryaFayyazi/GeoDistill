#!/bin/bash
# LV (README "LV lock" / "LV rehearsal"): live gate. Resumable by parts of 2,240 episodes. On two GPUs: PART=0/2 and PART=1/2, then STAGE=analyze.
# CFG=<config> LOCK=<first 16 hex of its sha256> SPLIT=gd_fe|gd_fd STAGE=run|analyze [ARMS="a b"]. gd_fd is the development rehearsal.
set -uo pipefail
G=/home/arya/geodistill/scripts; R=/home/arya/geodistill/results; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; : "${CFG:?}" "${SPLIT:?}"; IFS=/ read -r P N <<< "${PART:-0/1}"; export LV_PORT=$((8181 + P)); echo "LV START $SPLIT ${STAGE:?} part $P/$N $(date)"
[ "$(sha256sum $CFG | cut -c1-16)" = "${LOCK:?}" ] || { echo "LV FAILED: config is not the locked one"; exit 1; }
L="$PY $G/geo_lv.py"; O="cfg=$CFG split=$SPLIT"
case $STAGE in
run)
  A=(${ARMS:-$($L arms $O)}); [ ${#A[@]} -gt 0 ] || { echo "LV FAILED: no arms"; exit 1; }
  if [ $P = 0 ]; then $L run arm=${A[-1]} test=1 $O || { echo "LV SMOKE FAILED"; exit 1; }; echo "LV SMOKE PASSED $(date)"; fi
  for i in "${!A[@]}"; do [ $((i % N)) = $P ] || continue; $L run arm=${A[$i]} $O || { echo "LV RUN FAILED ${A[$i]}"; exit 1; }; echo "LV ARM DONE ${A[$i]} $(date)"; done;;
analyze) $L analyze $O || { echo "LV ANALYZE FAILED"; exit 1; };;
*) echo "LV FAILED: unknown stage"; exit 1;;
esac
echo "LV DONE $SPLIT $STAGE part $P/$N $(date)"
