#!/bin/bash
# One GPU job (no scheduler handover between them): E4 (README "E4 lock"), T-nf ("T-nf lock"), VH ("VH lock").
bash /home/arya/geodistill/slurm/geo_e4.sh; echo "CHAIN E4 EXIT $?"
bash /home/arya/geodistill/slurm/geo_tnf.sh; echo "CHAIN TNF EXIT $?"
bash /home/arya/geodistill/slurm/geo_vh.sh; echo "CHAIN VH EXIT $?"
