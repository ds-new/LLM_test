#!/usr/bin/env bash
# Decision agent, 2026-12-25 16:30: restart the trimmed tiny P0+P1 queue (10 runs, 5 per GPU) after patch 11.
# 15:53-16:25 every run crashed at its first diagnostics (step 1000): run_diagnostics ran outside autocast and the
# FlashAttention-2 kernels take only bf16/fp16; each retry restarted from step 0 (the step-1000 checkpoint comes after
# the diagnostics). Patch 11 runs diagnostics under autocast and lets the flash path take fp32. A 60-step smoke run with
# eval / diagnostics / checkpoint every 20 steps passed before this restart. wandb logs offline (patch 9).
set -uo pipefail
A=/root/autodl-tmp/lm05b_agents
source /root/autodl-tmp/lm05b_env.sh
cd /root/autodl-tmp/lm05b
note() { echo "- $(date '+%F %T') abl_queue: $*" | tee -a "$A/decisions.md"; }
note "restarting the trimmed tiny P0+P1 queue (10 runs) on both GPUs after patch 11 (diagnostics under autocast)"
STAGE=tiny MAX_PRIO=P1 bash scripts/ablations_parallel.sh
note "tiny P0+P1 queue finished (rc=$?)"
