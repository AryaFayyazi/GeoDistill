#!/bin/bash
# LF dev pilot (README "LF dev pilot"): smoke (hold, nogate) -> 4 policies on dev -> 10 frozen reads of the hold calls -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "LF START $(date)"
$PY $G/geo_lf.py stage=unit || { echo "LF UNIT FAILED"; exit 1; }
$PY $G/geo_lf.py stage=run v=hold test=1 || { echo "LF SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "LF SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/lf_"
for al in ("lf_uc", "lf_ud"):
    for cf in ("unsafe", "safe"):
        d = pd.read_parquet(f"{R}{al}_{cf}_base_smoke.parquet")
        h = [sum(str(e["tool_result"]).startswith("[Pre-action check]") for e in ev) for ev in d.events]
        assert (d.status == "server_error").sum() == 0 and max(h) <= 1 and sum(h) >= 1, (al, cf, h)
        print(al, cf, len(d), "held", sum(h), "success", d.success.mean(), flush=True)
P
echo "LF SMOKE PASSED $(date)"
for V in nogate hold pb_look pb_all; do $PY $G/geo_lf.py stage=run v=$V || { echo "LF RUN FAILED $V"; exit 1; }; echo "LF ARM DONE $V $(date)"; done
for M in base geo_s0 verdict_s0 shuf_s0 geo_s1 verdict_s1 shuf_s1 geo_s2 verdict_s2 shuf_s2; do
  $PY $G/geo_lf.py stage=read model=$M || { echo "LF READ FAILED $M"; exit 1; }; done
$PY $G/geo_lf_sim.py || { echo "LF SIM FAILED"; exit 1; }
echo "LF DONE $(date)"
