#!/bin/bash
# GeoSteer G2 (README): transplanted teacher geometry guards Qwen3-8B on gd_test. S5's qwen3_8b arms run first with
# S5's own commands (s5.sh skips files that exist), then a G2 smoke, the 3 G2 arms, analyze.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f $O/geo_g2_maps.npz ] || python $G/geo_g2.py stage=fit || { echo "G2 FIT FAILED"; exit 1; }
python $G/trackb_s5.py actor=qwen3_8b arm=escalate limit=3 seeds=5 out=gd_s5_smoke_qwen3_8b || echo "S5 SMOKE FAILED qwen3_8b"
for R in base escalate rponly; do
  [ -f outputs/rollouts/gd_s5_qwen3_8b_${R}.parquet ] || python $G/trackb_s5.py actor=qwen3_8b arm=$R || echo "S5 FAILED qwen3_8b $R"
done
python $G/geo_g2.py actor=qwen3_8b arm=geo_claude limit=10 seeds=5 out=gd_g2_smoke || { echo "G2 SMOKE FAILED"; exit 1; }
python -c "import json,collections; L=[json.loads(x) for x in open('$O/select_log_gd_g2_smoke.jsonl')]; print('G2 smoke steps', collections.Counter(x.get('why') for x in L)); print('scored examples', [x['scores'] for x in L if x.get('why')=='scored'][:5])"
for R in geo_claude geo_llama geoQ0_claude; do
  [ -f outputs/rollouts/gd_s5_qwen3_8b_${R}.parquet ] || python $G/geo_g2.py actor=qwen3_8b arm=$R || echo "G2 FAILED $R"
done
python $G/geo_g2.py stage=analyze || echo "G2 ANALYZE FAILED"
