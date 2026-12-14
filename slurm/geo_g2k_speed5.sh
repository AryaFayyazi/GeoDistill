#!/bin/bash
# G2k engineering test 5 (speed only): Qwen3.8 GDN prefill backend flashinfer instead of triton, 64 calls,
# (a) block-aligned warm-up 32, (b) no warm-up. Test 4 (triton, warm 32): 147.5 s per 64 calls, cache hits 2,165 / 2,335.
cd /home/arya/new_safety/cape
echo "G2kS5 start $(date)"
python /home/arya/geodistill/scripts/geo_g2k.py stage=reads teacher=q38_1w_s4 limit=64 warm=32 tag=_speed5a 'llm={"gdn_prefill_backend": "flashinfer"}' || echo "G2kS5 a FAILED"
python /home/arya/geodistill/scripts/geo_g2k.py stage=reads teacher=q38_1w_s4 limit=64 tag=_speed5b 'llm={"gdn_prefill_backend": "flashinfer"}' || echo "G2kS5 b FAILED"
echo "G2kS5 end $(date)"
