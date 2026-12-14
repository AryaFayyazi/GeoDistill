#!/bin/bash
# One GPU job (avoids a scheduler handover between them): E4 (README "E4 lock"), then T-nf (README "T-nf lock").
bash /home/arya/geodistill/slurm/geo_e4.sh; echo "CHAIN E4 EXIT $?"
bash /home/arya/geodistill/slurm/geo_tnf.sh; echo "CHAIN TNF EXIT $?"
