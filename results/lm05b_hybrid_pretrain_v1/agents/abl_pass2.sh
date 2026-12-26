#!/usr/bin/env bash
# Second pass of the tiny P0+P1 queue on one GPU (decisions.md 2026-12-25 18:20). Once this GPU's first-pass worker
# exits, run the queue again: DONE runs are skipped and claims keep the two GPUs apart, so this pass takes the runs that
# stopped at start-up before the override fix (a0_lr1e-3, a0_lr4e-3; a2_adamw_lr2e-3 if the first pass has not).
#   bash lm05b_agents/abl_pass2.sh GPU FIRST_PASS_WORKER_PID
set -uo pipefail
K=$1; W=$2
A=/root/autodl-tmp/lm05b_agents
source /root/autodl-tmp/lm05b_env.sh
cd /root/autodl-tmp/lm05b
while kill -0 "$W" 2>/dev/null; do sleep 30; done
echo "- $(date '+%F %T') abl_pass2: GPU $K first-pass worker $W finished; second pass starts" | tee -a "$A/decisions.md"
CUDA_VISIBLE_DEVICES=$K NGPU=1 CLAIM=1 STAGE=tiny MAX_PRIO=P1 bash scripts/ablations.sh
rc=$?
echo "- $(date '+%F %T') abl_pass2: GPU $K second pass finished (rc=$rc)" | tee -a "$A/decisions.md"
