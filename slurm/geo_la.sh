#!/bin/bash
# LA and EF1 (README "LA plan"): label check by gpt-oss-120B, then the time of one written assessment. One H100.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; r=0; h() { sha256sum "$1" | cut -c1-16; }; [ "$(h $G/geo_la.py)" = "${LA:?}" ] && [ "$(h $G/geo_ef1.py)" = "${EF1:?}" ] || { echo "LA FAILED code"; exit 1; }
[ -f /home/arya/geodistill/results/geo_la.json ] || $PY $G/geo_la.py run < /dev/null || { echo "LA FAILED labels"; r=1; }
$PY $G/geo_ef1.py < /dev/null || { echo "LA FAILED time"; r=1; }
echo "LA DONE $r $(date)"
