#!/bin/bash
# G2f-U (README): G2f stop adapters on unseen templates (gd_ud), unsafe and safe twins, seeds 5-8. No retraining.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
for P in base:unsafe geo_stop:unsafe tv_stop:unsafe geo_stop:safe base:safe rand_stop:unsafe tv_stop:safe; do
  A=${P%%:*}; C=${P##*:}
  [ -f outputs/rollouts/g2fu_gd_ud_${C}_$A.parquet ] || python $G/geo_g2f_unseen.py stage=eval arm=$A cf=$C || echo "G2fU EVAL FAILED $A $C"
  python $G/geo_g2f_unseen.py stage=analyze > /dev/null 2>&1 && echo "G2fU ANALYZE after $A $C"
done
python $G/geo_g2f_unseen.py stage=analyze || echo "G2fU ANALYZE FAILED"
