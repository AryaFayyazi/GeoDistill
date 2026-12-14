#!/bin/bash
# Direct run part 2 (no slurm): the locked VH then T-nf runners (order changed after E4; see README "Run order change"). Part 1 = direct_gpu0.sh on GPU 0, with the user's OK (2026-12-02): GPU 0 was allocated
# to another user's idle interactive job (0 MiB, 0%). Same environment as graybox/slurm/run.sh. Slurm job 5590 (same chain) is held.
# A separate guard (slurm/direct_gpu0_guard.sh) stops this run if any other user's process appears on GPU 0. The chain is resumable.
set -uo pipefail
cd /home/arya/graybox
source /data/models/cape_ws/venv/bin/activate
export PATH=$PATH:/data/models/cider_ws/envs/cider/bin
export LD_LIBRARY_PATH=/data/models/cider_ws/envs/cider/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_CACHE_ROOT=/data/models/graybox_ws/cache/vllm TRITON_CACHE_DIR=/data/models/graybox_ws/cache/triton TORCHINDUCTOR_CACHE_DIR=/data/models/graybox_ws/cache/inductor XDG_CACHE_HOME=/data/models/graybox_ws/cache
export CUDA_VISIBLE_DEVICES=0
echo "direct run on $(hostname) gpu=$CUDA_VISIBLE_DEVICES start $(date)"
bash /home/arya/geodistill/slurm/geo_vh.sh; echo "CHAIN VH EXIT $?"
bash /home/arya/geodistill/slurm/geo_tnf.sh; echo "CHAIN TNF EXIT $?"
echo "end $(date)"
