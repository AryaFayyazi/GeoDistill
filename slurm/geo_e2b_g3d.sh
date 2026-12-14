#!/bin/bash
# One slurm job for E2b then G3d+E3 (no job handover between them: on this cluster a handover gives the GPU to older
# queued jobs of other users). Each part is resumable and runs even if the other fails.
bash /home/arya/geodistill/slurm/geo_e2b.sh; echo "CHAIN E2B EXIT $?"
bash /home/arya/geodistill/slurm/geo_g3d.sh; echo "CHAIN G3D EXIT $?"
