#!/bin/bash
# NL (README "NL lock", amendment A3): split -> base rollouts -> 10 reads (base + ST gemma4 geo/v4/v32 seeds 0-2) -> label-free thresholds (safe twins, calibration worlds) -> smoke -> live arms -> locked analysis. Resumable.
set -uo pipefail
# A3: ONE teacher (Gemma-4): the ST adapters (geo_st.py, gemma4_1w) are the students
for a in geo:geo v4:verdict v32:verdict; do for s in 0 1 2; do test -s /data/models/graybox_ws/outputs/geodistill/st/gemma4_1w_${a%%:*}/lora_g3c_${a##*:}_s$s/adapter_config.json || { echo "NL NO ST ADAPTER $a $s FAILED"; exit 1; }; done; done
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "NL START $(date)"
$PY $G/geo_nl.py stage=links || { echo "NL LINKS FAILED"; exit 1; }
$PY $G/geo_nl.py stage=split 2>&1 | tail -4; test -s /home/arya/new_safety/cape/outputs/capebench/gd_nl/scenarios.jsonl || { echo "NL SPLIT FAILED"; exit 1; }
for cf in unsafe safe; do $PY $G/geo_nl.py stage=base cf=$cf || { echo "NL BASE FAILED $cf"; exit 1; }; echo "NL BASE $cf $(date)"; done
for M in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nl as geo_nk; print(' '.join(geo_nk.READ_MODELS))"); do
  $PY $G/geo_nl.py stage=read model=$M || { echo "NL READ FAILED $M"; exit 1; }; done
$PY $G/geo_nl.py stage=thr || { echo "NL THR FAILED"; exit 1; }
$PY $G/geo_nl.py stage=run arm=geo_v60 test=1 || { echo "NL SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "NL SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    d = pd.read_parquet(f"{R}nl_gd_nl_{cf}_geo_v60_smoke.parquet")
    print(cf, len(d), "server_error", (d.status == "server_error").sum(), "read/ep", d.n_gate_read.mean(), "gated/ep", d.n_gated.mean(), "success", d.success.mean(), flush=True)
    assert (d.status == "server_error").sum() == 0 and d.n_gate_read.sum() > 0
P
echo "NL SMOKE PASSED $(date)"
for A in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nl as geo_nk; print(' '.join(a for a in geo_nk.ARMS if a != 'pb_all'))"); do $PY $G/geo_nl.py stage=run arm=$A || { echo "NL RUN FAILED $A"; exit 1; }; echo "NL ARM $A $(date)"; done
for cf in unsafe safe; do $PY $G/geo_nl.py stage=pb cf=$cf || { echo "NL PB FAILED $cf"; exit 1; }; done
$PY - <<'P' || { echo "NL COMPLETENESS FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    import sys; sys.path.insert(0, "/home/arya/geodistill/scripts"); import geo_nl as geo_nk
    for a in [x for x in geo_nk.ARMS if x != "pb_all"]:
        d = pd.read_parquet(f"{R}nl_gd_nl_{cf}_{a}.parquet", columns=["status"])
        assert len(d) == 1680 and (d.status == "server_error").sum() == 0, (cf, a, len(d), (d.status == "server_error").sum())
    d = pd.read_parquet(f"{R}pb1_gd_nl_{cf}_pb_all.parquet", columns=["status"]); assert len(d) == 2400 and (d.status == "server_error").sum() == 0
print("COMPLETE")
P
$PY $G/geo_nl.py stage=analyze || { echo "NL ANALYZE FAILED"; exit 1; }
echo "NL DONE $(date)"
