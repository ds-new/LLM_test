#!/bin/bash
# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py.
# Chain B (follows check_2240_chainB.sh): the layer-0 ablations of the 0.95 procedure (zero, control, cf, pos, floorall)
# and the swap on N = 24000, 7671 from runs/a800x2_s1; cf <= pos also for the previous check's step 22889 (its ablate4 file).
# The 64-document duplicate DiD (dupnll, did) is not part of the anneal set (00:55 item 1). Runs with chain A.
# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.
# Started by check_a24000_start.sh (or: (set -C; bash check_a24000_chainB.sh > chainB_a24000.log 2>&1 < /dev/null &)).
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
for f in ablate3_a24000.log ablate4_a24000.log cfpos_a24000.log ablate5_a24000.log swap_a24000.log ablate3_24000.json ablate4v2_24000_cf-pos.json ablate5_24000_floorall_h0-floorall5.json; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00007671/model.pt ablate4v2_22889_cf-pos.json; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
echo "start $(date +%T)"
nice -n 19 python3 check_a24000_ablate3.py 24000 base,zero,zeroctl 8 > ablate3_a24000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_a24000_ablate4.py 24000 cf,pos 8 > ablate4_a24000.log 2>&1
echo "ablate4 done $(date +%T)"
nice -n 19 python3 check_0235_cfpos.py 22889 24000 > cfpos_a24000.log 2>&1
echo "cfpos done $(date +%T)"
nice -n 19 python3 check_a24000_ablate5.py 24000 floorall_h0,floorall5 8 > ablate5_a24000.log 2>&1
echo "ablate5 done $(date +%T)"
nice -n 19 python3 check_a24000_swap.py 7671 24000 > swap_a24000.log 2>&1
echo "done $(date +%T)"
