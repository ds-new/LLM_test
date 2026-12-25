#!/usr/bin/env bash
# Decision agent's standing orders between check-ins (so the GPUs never wait for the next check):
#   1. when the ablation data is frozen (ABL_DATA_READY), fetch FinePhrase for ablation a14 in the background
#   2. run the P0 + P1 tiny ablation queue, one single-GPU run per GPU (scripts/ablations_parallel.sh)
# Everything after that (G1 decisions, stage 1) is decided at a check-in.
set -uo pipefail
A=/root/autodl-tmp/lm05b_agents
L=/root/autodl-tmp/logs
source /root/autodl-tmp/lm05b_env.sh
cd /root/autodl-tmp/lm05b
note() { echo "- $(date '+%F %T') pipeline: $*" | tee -a "$A/decisions.md"; }
while [ ! -f "$A/ABL_DATA_READY" ]; do sleep 60; done
note "ablation data frozen (meta_abl.json); starting FinePhrase fetch for a14 and the tiny P0+P1 queue on both GPUs"
FP=/root/autodl-tmp/data/tok/finephrase
( nice -n 10 python -m lm05b.data.fetch prepare --hub modelscope --tokenizer /root/autodl-tmp/tokenizer \
    --raw /root/autodl-tmp/raw --workers 2 --tok_threads 3 --batch_bytes 2e9 --repo HuggingFaceFW/finephrase \
    --path table --path math --path faq --path tutorial --text_field 'rollout_results[0].text' \
    --out "$FP" --target_tokens 0.25e9 --val_docs 0 \
  && cp "$FP/meta.json" "$FP/meta_abl.json" && echo "[finephrase] frozen $FP/meta_abl.json" ) > "$L/finephrase_abl.log" 2>&1 &
STAGE=tiny MAX_PRIO=P1 bash scripts/ablations_parallel.sh
note "tiny P0+P1 queue finished (rc=$?)"
