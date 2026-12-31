#!/bin/bash
# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py.
# Chain C (follows check_2240_chainC.sh): heads outside layer 0 (11:15 rules, judged on the rows 22889/23000/24000, (iii) scaled per
# 1000 steps), the flip analysis for flagged heads on (P, N), the single-head baselines (check_0600_ablate6.py) for the
# set in ab6_a24000_vars.txt (written by chain A's table script unless it already exists) and the 0.95 branch (b095).
# Waits for chain A (at most two heavy jobs: B and C): at most 90 minutes for its done line, and it stops with one line
# when chain A has exited without it. Saves the compute-apps reading about 60 s after the longest job (the single-head
# baselines) starts.
# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.
# Started by check_a24000_start.sh (or: (set -C; bash check_a24000_chainC.sh > chainC_a24000.log 2>&1 < /dev/null &)).
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
gpu() { { echo "# $(date '+%F %T') $1"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > "gpu_$1_a24000.txt" 2>&1; }
for f in heads_a24000.log flip_a24000.log ablate6_a24000.log ablate6_b095_a24000.log heads_a24000_flags.txt a_cache_a24000.json b095_a24000.txt gpu_longest_a24000.txt; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
if ls ablate6_24000_*.json > /dev/null 2>&1; then echo "exists: ablate6_24000_*.json (no output is overwritten)"; exit 1; fi
for f in /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022000/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022889/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023000/model.pt; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
T0=$(date +%s)
while ! grep -q '^done' chainA_a24000.log 2>/dev/null; do
  if ! pgrep -f 'check_a24000_chainA\.sh' > /dev/null; then
    sleep 5
    if grep -q '^done' chainA_a24000.log 2>/dev/null; then break; fi
    echo "chain A exited without its done line: chain C stops $(date +%T)"; exit 1
  fi
  if [ $(( $(date +%s) - T0 )) -ge 5400 ]; then echo "no done line from chain A in 90 minutes: chain C stops $(date +%T)"; exit 1; fi
  sleep 10
done
for f in floor_all_7671.json floor_all_11000.json floor_all_12000.json floor_all_13000.json floor_all_14000.json floor_all_15000.json floor_all_16000.json floor_all_17000.json floor_all_18000.json floor_all_19000.json floor_all_20000.json floor_all_21000.json floor_all_22000.json floor_all_22889.json floor_all_23000.json floor_all_24000.json /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022000/model.pt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022889/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023000/model.pt; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
echo "start $(date +%T)"
nice -n 19 python3 check_a24000_heads.py > heads_a24000.log 2>&1
FL=$(cat heads_a24000_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_a24000_flip.py "$FL" 23000 24000 > flip_a24000.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
if [ ! -e ab6_a24000_vars.txt ]; then echo "ab6_a24000_vars.txt missing (see track_a24000.log): no single-head baselines"; fi
AB=$(cat ab6_a24000_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then
  nice -n 19 python3 check_a24000_ablate6.py 24000 "$AB" 8 > ablate6_a24000.log 2>&1 &
  J=$!; sleep 60; gpu longest; wait $J
fi
B95=$(nice -n 19 python3 check_a24000_b095.py); RC=$?
if [ "$RC" -ne 0 ]; then echo "b095 FAIL $(date +%T) rc=$RC: the 0.95 branch is left for a manual verdict"; elif [ -n "$B95" ]; then nice -n 19 python3 check_a24000_ablate6.py 24000 "$B95" 8 > ablate6_b095_a24000.log 2>&1; fi
echo "b095 done $(date +%T) [$B95] rc=$RC"
echo "done $(date +%T) ablate6 [$AB]"
