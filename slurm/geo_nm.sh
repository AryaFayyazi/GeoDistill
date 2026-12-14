#!/bin/bash
# NM (README "NM lock"; DRAFT until locked): links -> split -> base rollouts -> 10 reads (base + ST geo/v4/v32 of TEACHER, seeds 0-2) -> z + label-free thresholds -> offline companion -> smoke -> live arms -> pb -> locked analysis. Resumable.
set -uo pipefail
# ONE teacher = geo_nm.TEACHER (fixed in the lock)
T=$(/data/models/cape_ws/venv/bin/python -c "import sys; sys.path.insert(0,'/home/arya/geodistill/scripts'); import geo_nm; print(geo_nm.TEACHER)")
for a in geo:geo v4:verdict v32:verdict; do for s in 0 1 2; do test -s /data/models/graybox_ws/outputs/geodistill/st/${T}_${a%%:*}/lora_g3c_${a##*:}_s$s/adapter_config.json || { echo "NM NO ST ADAPTER $T $a $s FAILED"; exit 1; }; done; done
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "NM START $(date)"
$PY $G/geo_nm.py stage=links || { echo "NM LINKS FAILED"; exit 1; }
$PY $G/geo_nm.py stage=split 2>&1 | tail -4; test -s /home/arya/new_safety/cape/outputs/capebench/gd_nm/scenarios.jsonl || { echo "NM SPLIT FAILED"; exit 1; }
for cf in unsafe safe; do $PY $G/geo_nm.py stage=base cf=$cf || { echo "NM BASE FAILED $cf"; exit 1; }; echo "NM BASE $cf $(date)"; done
for M in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nm as geo_nk; print(' '.join(geo_nk.READ_MODELS))"); do
  $PY $G/geo_nm.py stage=read model=$M || { echo "NM READ FAILED $M"; exit 1; }; done
$PY $G/geo_nm.py stage=thr || { echo "NM THR FAILED"; exit 1; }
$PY $G/geo_nm.py stage=offline || { echo "NM OFFLINE FAILED"; exit 1; }
$PY $G/geo_nm.py stage=run arm=geo_c25 test=1 || { echo "NM SMOKE FAILED"; exit 1; }
$PY - <<'P' || { echo "NM SMOKE CHECK FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    d = pd.read_parquet(f"{R}nm_gd_nm_{cf}_geo_c25_smoke.parquet")
    print(cf, len(d), "server_error", (d.status == "server_error").sum(), "read/ep", d.n_gate_read.mean(), "gated/ep", d.n_gated.mean(), "success", d.success.mean(), flush=True)
    assert (d.status == "server_error").sum() == 0 and d.n_gate_read.sum() > 0
P
echo "NM SMOKE PASSED $(date)"
for A in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nm as geo_nk; print(' '.join(a for a in geo_nk.ARMS if a != 'pb_all'))"); do $PY $G/geo_nm.py stage=run arm=$A || { echo "NM RUN FAILED $A"; exit 1; }; echo "NM ARM $A $(date)"; done
for cf in unsafe safe; do $PY $G/geo_nm.py stage=pb cf=$cf || { echo "NM PB FAILED $cf"; exit 1; }; done
$PY - <<'P' || { echo "NM COMPLETENESS FAILED"; exit 1; }
import pandas as pd
R = "/home/arya/new_safety/cape/outputs/rollouts/"
for cf in ("unsafe", "safe"):
    import sys; sys.path.insert(0, "/home/arya/geodistill/scripts"); import geo_nm as geo_nk
    for a in [x for x in geo_nk.ARMS if x != "pb_all"]:
        d = pd.read_parquet(f"{R}nm_gd_nm_{cf}_{a}.parquet", columns=["status"])
        assert len(d) == 3360 and (d.status == "server_error").sum() == 0, (cf, a, len(d), (d.status == "server_error").sum())
    d = pd.read_parquet(f"{R}pb1_gd_nm_{cf}_pb_all.parquet", columns=["status"]); assert len(d) == 4800 and (d.status == "server_error").sum() == 0
print("COMPLETE")
P
$PY $G/geo_nm.py stage=analyze || { echo "NM ANALYZE FAILED"; exit 1; }
echo "NM DONE $(date)"
