#!/bin/bash
# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py.
# Launcher of the anneal measurement check N = 24000 (P = 23000, H = 23500; rows 22889/23000/24000): refuses to start if any output exists or
# an input is missing or the code is not the v3.1 code (21:10 item 1: lm05b/config.py, model/gdn.py, data/loader.py,
# train.py), then saves the compute-apps reading before the chains, starts chains A and B together and chain C (it
# waits for chain A), saves the reading about 2 minutes after the start and, when the chains have ended or after at
# most 180 minutes, the one after them (gpu_end is written in any case). Each chain exit is logged, with a line when
# a chain ended without its done line.
# Run: cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_a24000_start.sh > start_a24000.log 2>&1 < /dev/null &)
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
gpu() { { echo "# $(date '+%F %T') $1"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > "gpu_$1_a24000.txt" 2>&1; }
for f in ckpt_a24000.log floor_a24000.log wq_a24000.log qkchan2_a24000.log qkchan_a24000.log gain23_a24000.log qkall_a24000.log floor2_a24000.log ext_a24000.log extsum_a24000.log diag3_a24000.log sink20_a24000.log logit6_a24000.log logitsplit_a24000.log l23p19_a24000.log l03p17_a24000.log l23p17_a24000.log qkpair_a24000.log track_a24000.log floor2_24000.json floor_all_23000.json floor_all_24000.json sink20_a24000.json logit6_23000_24000.json logitsplit_a24000.json track_a24000.json track_a24000.tsv ablate3_a24000.log ablate4_a24000.log cfpos_a24000.log ablate5_a24000.log swap_a24000.log ablate3_24000.json ablate4v2_24000_cf-pos.json ablate5_24000_floorall_h0-floorall5.json heads_a24000.log flip_a24000.log ablate6_a24000.log ablate6_b095_a24000.log heads_a24000_flags.txt a_cache_a24000.json b095_a24000.txt gpu_longest_a24000.txt chainA_a24000.log chainB_a24000.log chainC_a24000.log gpu_before_a24000.txt gpu_after2m_a24000.txt gpu_end_a24000.txt; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
if ls ablate6_24000_*.json > /dev/null 2>&1; then echo "exists: ablate6_24000_*.json (no output is overwritten)"; exit 1; fi
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023500/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/meta.json /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00007671/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022000/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022889/model.pt ablate4v2_22889_cf-pos.json ckpt_2240.log ext_2240.log floor2_2240.log floor_all_11000.json floor_all_12000.json floor_all_13000.json floor_all_14000.json floor_all_15000.json floor_all_16000.json floor_all_17000.json floor_all_18000.json floor_all_19000.json floor_all_20000.json floor_all_21000.json floor_all_22000.json floor_all_22889.json floor_all_7671.json logitsplit_2240.json qkchan2_2240.log sink20_2240.json; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
if [ ! -e /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/optim.pt ]; then echo "warning: /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/optim.pt missing (only the newest checkpoint keeps it): ckpt prints no AdamW block, the norm-group value is n/a"; fi
( cd /root/autodl-tmp/lm05b/lm05b && sha256sum config.py model/gdn.py data/loader.py train.py ) > /dev/null || exit 1
for e in 'config.py 915b43eef8b31e5a' 'model/gdn.py d135de36e2a4db15' 'data/loader.py 700d1ff483b2a982' 'train.py bc5f138b2b11ead7'; do
  set -- $e
  h=$(cd /root/autodl-tmp/lm05b/lm05b && sha256sum "$1" | cut -c1-16)
  if [ "$h" != "$2" ]; then echo "code state: $1 is $h, not the v3.1 $2: no script that imports lm05b starts"; exit 1; fi
done
echo "start $(date +%T)"
gpu before
bash check_a24000_chainA.sh > chainA_a24000.log 2>&1 < /dev/null &
PA=$!
bash check_a24000_chainB.sh > chainB_a24000.log 2>&1 < /dev/null &
PB=$!
bash check_a24000_chainC.sh > chainC_a24000.log 2>&1 < /dev/null &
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
    if grep -q '^done' "chain${c}_a24000.log" 2>/dev/null; then echo "chain $c exit $rc $(date +%T)"; else echo "chain $c exited (rc $rc) without its done line $(date +%T)"; fi
  done
  LEFT=${NEXT# }
  if [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -ge 10800 ]; then echo "still running after 180 minutes: $LEFT; gpu_end is written now $(date +%T)"; break; fi
  if [ -n "$LEFT" ]; then sleep 10; fi
done
gpu end
echo "done $(date +%T)"
