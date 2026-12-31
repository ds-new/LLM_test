#!/bin/bash
# 2026-12-30 12:45 check: derived for the anneal measurement check N = 26000 by mk_anneal.py.
# Launcher of the anneal measurement check N = 26000 (P = 25000, H = 25500; rows 22889/23000/24000/25000/26000): refuses to start if any output exists or
# an input is missing or the code is not the v3.1 code (21:10 item 1: lm05b/config.py, model/gdn.py, data/loader.py,
# train.py), then saves the compute-apps reading before the chains, starts chains A and B together and chain C (it
# waits for chain A), saves the reading about 2 minutes after the start and, when the chains have ended or after at
# most 180 minutes, the one after them (gpu_end is written in any case). Each chain exit is logged, with a line when
# a chain ended without its done line.
# Run: cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_a26000_start.sh > start_a26000.log 2>&1 < /dev/null &)
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
gpu() { { echo "# $(date '+%F %T') $1"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > "gpu_$1_a26000.txt" 2>&1; }
for f in ckpt_a26000.log floor_a26000.log wq_a26000.log qkchan2_a26000.log qkchan_a26000.log gain23_a26000.log qkall_a26000.log floor2_a26000.log ext_a26000.log extsum_a26000.log diag3_a26000.log sink20_a26000.log logit6_a26000.log logitsplit_a26000.log l23p19_a26000.log l03p17_a26000.log qkpair_a26000.log track_a26000.log floor2_26000.json floor_all_26000.json sink20_a26000.json logit6_25000_26000.json logitsplit_a26000.json track_a26000.json track_a26000.tsv ablate3_a26000.log ablate4_a26000.log cfpos_a26000.log ablate5_a26000.log swap_a26000.log ablate3_26000.json ablate4v2_26000_cf-pos.json ablate5_26000_floorall_h0-floorall5.json heads_a26000.log flip_a26000.log ablate6_a26000.log ablate6_b095_a26000.log heads_a26000_flags.txt a_cache_a26000.json b095_a26000.txt gpu_longest_a26000.txt chainA_a26000.log chainB_a26000.log chainC_a26000.log gpu_before_a26000.txt gpu_after2m_a26000.txt gpu_end_a26000.txt; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
if ls ablate6_26000_*.json > /dev/null 2>&1; then echo "exists: ablate6_26000_*.json (no output is overwritten)"; exit 1; fi
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00025000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00025500/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/meta.json /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00007671/model.pt a_cache_a25000.json ablate4v2_25000_cf-pos.json floor_all_11000.json floor_all_12000.json floor_all_13000.json floor_all_14000.json floor_all_15000.json floor_all_16000.json floor_all_17000.json floor_all_18000.json floor_all_19000.json floor_all_20000.json floor_all_21000.json floor_all_22000.json floor_all_22889.json floor_all_23000.json floor_all_24000.json floor_all_25000.json floor_all_7671.json track_a25000.json; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
if [ ! -e /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/optim.pt ]; then echo "warning: /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/optim.pt missing (only the newest checkpoint keeps it): ckpt prints no AdamW block, the norm-group value is n/a"; fi
( cd /root/autodl-tmp/lm05b/lm05b && sha256sum config.py model/gdn.py data/loader.py train.py ) > /dev/null || exit 1
for e in 'config.py 915b43eef8b31e5a' 'model/gdn.py d135de36e2a4db15' 'data/loader.py 700d1ff483b2a982' 'train.py bc5f138b2b11ead7'; do
  set -- $e
  h=$(cd /root/autodl-tmp/lm05b/lm05b && sha256sum "$1" | cut -c1-16)
  if [ "$h" != "$2" ]; then echo "code state: $1 is $h, not the v3.1 $2: no script that imports lm05b starts"; exit 1; fi
done
echo "start $(date +%T)"
gpu before
bash check_a26000_chainA.sh > chainA_a26000.log 2>&1 < /dev/null &
PA=$!
bash check_a26000_chainB.sh > chainB_a26000.log 2>&1 < /dev/null &
PB=$!
bash check_a26000_chainC.sh > chainC_a26000.log 2>&1 < /dev/null &
PC=$!
T0=$(date +%s)
echo "chains A $PA, B $PB, C $PC started $(date +%T)"
sleep 120
gpu after2m
LEFT="A:$PA B:$PB C:$PC"
while [ -n "$LEFT" ]; do
  NEXT=""
  for e in $LEFT; do
    c=${e%%:*}; p=${e#*:}
    if kill -0 "$p" 2>/dev/null; then NEXT="$NEXT $e"; continue; fi
    wait "$p"; rc=$?
    if grep -q '^done' "chain${c}_a26000.log" 2>/dev/null; then echo "chain $c exit $rc $(date +%T)"; else echo "chain $c exited (rc $rc) without its done line $(date +%T)"; fi
  done
  LEFT=${NEXT# }
  if [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -ge 10800 ]; then echo "still running after 180 minutes: $LEFT; gpu_end is written now $(date +%T)"; break; fi
  if [ -n "$LEFT" ]; then sleep 10; fi
done
gpu end
echo "done $(date +%T)"
