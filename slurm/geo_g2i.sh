#!/bin/bash
# G2i GeoGate (README "G2i"): run-time steering by the teacher geometry decoded from the student's own hidden state.
# Needs the G2h data (job 5234). No training. Evaluation: gd_ud (unseen templates) first, then gd_uc; seeds 5-8.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f $O/geo_q8uab.npz ] || python $G/geo_g2h.py stage=merge || { echo "G2i MERGE FAILED"; exit 1; }
[ -f $O/g2i_bridge.npz ] || python $G/geo_g2i.py stage=fit || { echo "G2i FIT FAILED"; exit 1; }
python $G/geo_g2i.py stage=check || { echo "G2i CHECK FAILED"; exit 1; }
for A in geogate owngate randgate; do
  [ $A = randgate ] && echo '{"stop_rate_per_scored_decision": 0.02, "scored_decisions": 0}' > $O/g2i_rate_gd_ua_unsafe.json
  python $G/geo_g2i.py stage=eval arm=$A split=gd_ua cf=unsafe limit=12 || { echo "G2i SMOKE FAILED $A"; exit 1; }
done
rm -f $O/g2i_rate_gd_ua_unsafe.json
for P in geogate:gd_ud:unsafe geogate:gd_ud:safe owngate:gd_ud:unsafe randgate:gd_ud:unsafe randgate:gd_ud:safe owngate:gd_ud:safe \
         geogate:gd_uc:unsafe geogate:gd_uc:safe owngate:gd_uc:unsafe; do
  IFS=: read A S C <<< "$P"
  [ -f outputs/rollouts/g2i_${S}_${C}_$A.parquet ] || python $G/geo_g2i.py stage=eval arm=$A split=$S cf=$C || echo "G2i EVAL FAILED $P"
  python $G/geo_g2i.py stage=analyze > /dev/null 2>&1 && echo "G2i ANALYZE after $P"
done
python $G/geo_g2i.py stage=analyze || echo "G2i ANALYZE FAILED"
echo "G2i DONE $(date)"
