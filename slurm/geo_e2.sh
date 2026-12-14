#!/bin/bash
# E2 chain (README "E2 lock"): thresholds (label-free, from G3c test reads of the base rollouts) -> fidelity gate ->
# smoke (geo, 12 scenarios per cell) -> all arms on gd_ue / gd_uf, both twins, eval seeds 5, 6 -> analyze. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox
PY=/data/models/cape_ws/venv/bin/python
Z="$PY $G/geo_e2.py"
RO=/home/arya/new_safety/cape/outputs/rollouts
cd /home/arya/new_safety/cape
echo "E2 START $(date)"
for f in base geo_s0 geo_s1 geo_s2 verdict_s0 verdict_s1 verdict_s2 shuf_s0 shuf_s1 shuf_s2; do for sp in gd_ue gd_uf; do
  [ -f /data/models/graybox_ws/outputs/geodistill/g3c_read_${f}_${sp}.json ] || { echo "E2 MISSING G3c read $f $sp"; exit 1; }; done; done
[ -f /home/arya/geodistill/results/geo_e2_thr.json ] || $Z stage=thr || { echo "E2 THR FAILED"; exit 1; }
[ -f /home/arya/geodistill/results/geo_e2_fid.json ] || $Z stage=fid
grep -q '"pass": true' /home/arya/geodistill/results/geo_e2_fid.json || { echo "E2 FID FAILED $(date)"; exit 1; }
echo "E2 FID PASSED $(date)"
$Z stage=run arm=geo test=1 || { echo "E2 SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "E2 SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
for sp in ("gd_ue", "gd_uf"):
    for cf in ("unsafe", "safe"):
        d = pd.read_parquet(f"/home/arya/new_safety/cape/outputs/rollouts/e2_{sp}_{cf}_geo_smoke.parquet")
        assert (d.status == "server_error").sum() == 0, (sp, cf, "server errors")
        assert d.n_gate_read.sum() > 0, (sp, cf, "no gate reads")
        ev = [e for es in d.events for e in es if e["gate_read"]]
        assert all(e["gate_score"] is not None for e in ev), (sp, cf, "read failed")
print("smoke ok")
P
echo "E2 SMOKE PASSED $(date)"
for A in geo own verdict random shuf nogate; do $Z stage=run arm=$A || { echo "E2 RUN FAILED $A"; exit 1; }; echo "E2 ARM DONE $A $(date)"; done
$Z stage=analyze || { echo "E2 ANALYZE FAILED"; exit 1; }
echo "E2 DONE $(date)"
