#!/bin/bash
# After the last FIN read: the one FIN analysis (P=0 only), then the live test LV, in the published order. No choice is made here.
# P=0|1. P=1 waits for the FIN result before its first LV episode. Both locks are checked again by the scripts that this file calls.
set -uo pipefail
S=/home/arya/geodistill/slurm; R=/home/arya/geodistill/results; D=/data/models/graybox_ws/outputs/geodistill/fin/reads_done; : "${P:?}"
n=$(ls $D | grep -vc list); [ "$n" -ge 82 ] || { echo "AFTER FIN FAILED: $n of 82 reads"; exit 1; }
if [ "$P" = 0 ]; then
  [ -f $R/geo_fin_weights.json ] || STAGE=analyze LOCK=d580d4ac66ca90ce bash $S/geo_fin3.sh || { echo "AFTER FIN FAILED: analysis"; exit 1; }
else for i in $(seq 90); do [ -f $R/geo_fin_weights.json ] && break; sleep 60; done; fi
[ -f $R/geo_fin_weights.json ] || { echo "AFTER FIN FAILED: no FIN result"; exit 1; }
STAGE=run PART=$P/2 CFG=$R/geo_lv_config.json LOCK=8ff1cab5e8d9d20a SPLIT=gd_fe bash $S/geo_lv.sh
