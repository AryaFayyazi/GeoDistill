#!/bin/bash
# After E4 ends in the direct run (pgid in direct_gpu0.pgid), stop that run (it has just started T-nf), wait for GPU 0 to be free,
# start direct_gpu0_b.sh (VH, then T-nf) in a new session, and start the guard on it.
L=/data/models/graybox_ws/slurm_logs; D=/home/arya/geodistill/slurm; PG=$(cat $D/direct_gpu0.pgid)
until grep -aq "CHAIN E4 EXIT" $L/gdvh-direct.out || ! kill -0 -- -$PG 2>/dev/null; do sleep 30; done
echo "$(date) E4 part ended: $(grep -a 'CHAIN E4 EXIT' $L/gdvh-direct.out)"
kill -TERM -- -$PG 2>/dev/null; sleep 30; kill -KILL -- -$PG 2>/dev/null
U0=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==0{print $2}')
until [ -z "$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$U0 '$1==u')" ]; do sleep 10; done
echo "$(date) GPU 0 free; starting part 2"
setsid bash -c "echo \$\$ > $D/direct_gpu0.pgid; exec bash $D/direct_gpu0_b.sh" > $L/gdvh-direct2.out 2>&1 < /dev/null &
sleep 5; P2=$(cat $D/direct_gpu0.pgid); echo "$(date) part 2 pgid $P2"
setsid bash $D/direct_gpu0_guard.sh $P2 >> $L/gdvh-direct-guard.log 2>&1 < /dev/null &
echo "$(date) guard started"
