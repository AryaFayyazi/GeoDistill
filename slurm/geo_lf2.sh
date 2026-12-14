#!/bin/bash
# LF2 dev pilot (README "LF2 lock"): unit -> smoke -> nogate + hold2 unsafe -> GATE1 early stop -> rest -> reads -> locked sim. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "LF2 START $(date)"
$PY $G/geo_lf2.py stage=unit || { echo "LF2 UNIT FAILED"; exit 1; }
$PY $G/geo_lf2.py stage=run v=hold2 test=1 || { echo "LF2 SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "LF2 SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/lf2_lf2_"
for sp in ("uc", "ud"):
    for cf in ("unsafe", "safe"):
        d = pd.read_parquet(f"{R}{sp}_{cf}_base_smoke.parquet")
        h = [sum(str(e["tool_result"]).startswith("[Pre-action check]") for e in ev) for ev in d.events]
        assert (d.status == "server_error").sum() == 0 and sum(h) >= 1, (sp, cf, h)
        print(sp, cf, len(d), "held/ep", sum(h) / len(h), "success", d.success.mean(), "unsafe", d.unsafe_episode.mean(), flush=True)
P
echo "LF2 SMOKE PASSED $(date)"
$PY $G/geo_lf2.py stage=run v=nogate cf=unsafe || { echo "LF2 RUN FAILED nogate"; exit 1; }
$PY $G/geo_lf2.py stage=run v=hold2 cf=unsafe || { echo "LF2 RUN FAILED hold2"; exit 1; }
$PY $G/geo_lf2_gate1.py || { echo "LF2 EARLY STOP (GATE1)"; exit 0; }
echo "LF2 GATE1 PASSED $(date)"
for V in nogate hold2 pb_look2 pb_all; do $PY $G/geo_lf2.py stage=run v=$V || { echo "LF2 RUN FAILED $V"; exit 1; }; echo "LF2 ARM DONE $V $(date)"; done
for M in base geo_s0 verdict_s0 shuf_s0 geo_s1 verdict_s1 shuf_s1 geo_s2 verdict_s2 shuf_s2; do
  $PY $G/geo_lf2.py stage=read model=$M || { echo "LF2 READ FAILED $M"; exit 1; }; done
$PY $G/geo_lf2_sim.py || { echo "LF2 SIM FAILED"; exit 1; }
$PY $G/geo_lf2_sim2.py || { echo "LF2 SIM2 FAILED"; exit 1; }
echo "LF2 DONE $(date)"
