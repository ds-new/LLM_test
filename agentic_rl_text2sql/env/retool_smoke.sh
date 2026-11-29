#!/bin/bash
# retool_smoke.sh -- short ReTool RL run to validate the slime install,
# derived from slime@79aa41a8 examples/retool/retool_qwen3_4b_rl.sh with:
#   * no pkill -9 / ray stop --force: isolated ray head (own ports + temp dir),
#     stopped by environment tag on exit
#   * no wandb: tensorboard + local logs
#   * paths parameterized, everything on the data disk
#   * 2-GPU layout, small steps / batches / lengths, model-only checkpoints
#   * direct driver launch (LAUNCH_MODE=submit keeps `ray job submit`)
# Run detached:  bash run_job.sh -n retool -- bash retool_smoke.sh
# Resume test:   run again with the same OUT_DIR and a larger NUM_ROLLOUT
#                (picks up $SAVE automatically; optimizer not saved -> fresh optimizer).
#
# Parameters (env); [inferred] = chosen in the cloud, adjust after the first run:
#   HF_CKPT     HF dir of the policy (D1: our own SFT export, $ARL_ROOT/ckpt/retool_sft/sft_hf)
#   REF_LOAD    torch_dist of the same weights (D1: $ARL_ROOT/ckpt/retool_sft/sft_dist)
#   PROMPT_DATA dapo-math-17k jsonl (keys: prompt, label)     EVAL_DATA aime-2024 jsonl
#   OUT_DIR     $ARL_ROOT/ckpt/retool_rl_smoke
#   NUM_ROLLOUT=30 SAVE_INTERVAL=10 EVAL_INTERVAL=20 (0 disables eval)
#   ROLLOUT_BATCH=8 N_SAMPLES=8 GLOBAL_BATCH=64 [inferred: 1 optimizer step per rollout]
#   MAX_RESP_LEN=8192 EVAL_MAX_RESP_LEN=8192 N_EVAL_SAMPLES=2 [inferred; original 131072 / 16]
#   PARALLEL=dp2 (TP1, 2 engines x 1 GPU) | tp2 (TP2+SP, 1 engine x 2 GPUs)   [inferred]
#   MAX_TOKENS_PER_GPU=16384 SGL_MEM_FRACTION=0.7 [inferred]
#   ATTN_BACKEND=auto (Megatron; original "flash" = FA2/FA3, unavailable on sm_120) [inferred]
#   SGL_ATTN_BACKEND="" (let SGLang choose; try flashinfer/triton if it fails)
#   APPLY_CHAT_TEMPLATE=0 + GEN_MODULE=retool_adapter: generate_with_retool applies its own TOOL_TEMPLATE;
#               --apply-chat-template would template the prompt twice (train NOTES 13:58)
#   DRY=1       print the command only
set -uo pipefail
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[ "${DRY:-0}" = 1 ] && SKIP_ACTIVATE=1
SCRIPTS_DIR=${SCRIPTS_DIR:-$SELF_DIR}
source "$SELF_DIR/slime_launch_lib.sh"

C=$ARL_ROOT/ckpt
HF_CKPT=${HF_CKPT:-$C/retool_sft/sft_hf}
REF_LOAD=${REF_LOAD:-$C/retool_sft/sft_dist}
PROMPT_DATA=${PROMPT_DATA:-$ARL_ROOT/data/retool/dapo-math-17k/dapo-math-17k.jsonl}
EVAL_DATA=${EVAL_DATA:-$ARL_ROOT/data/retool/aime-2024/aime-2024.jsonl}
OUT_DIR=${OUT_DIR:-$C/retool_rl_smoke}
SAVE=${SAVE:-$OUT_DIR/dist}
NUM_ROLLOUT=${NUM_ROLLOUT:-30}
SAVE_INTERVAL=${SAVE_INTERVAL:-10}
EVAL_INTERVAL=${EVAL_INTERVAL:-20}
ROLLOUT_BATCH=${ROLLOUT_BATCH:-8}
N_SAMPLES=${N_SAMPLES:-8}
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
MAX_RESP_LEN=${MAX_RESP_LEN:-8192}
EVAL_MAX_RESP_LEN=${EVAL_MAX_RESP_LEN:-8192}
N_EVAL_SAMPLES=${N_EVAL_SAMPLES:-2}
PARALLEL=${PARALLEL:-dp2}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}
SGL_MEM_FRACTION=${SGL_MEM_FRACTION:-0.7}
ATTN_BACKEND=${ATTN_BACKEND:-auto}
SGL_ATTN_BACKEND=${SGL_ATTN_BACKEND:-}
APPLY_CHAT_TEMPLATE=${APPLY_CHAT_TEMPLATE:-0}
GEN_MODULE=${GEN_MODULE:-retool_adapter}   # adapter: list prompt -> user text, one template only (see NOTES)
NGPU=${NGPU:-$( [ "${DRY:-0}" = 1 ] && echo 2 || gpu_count)}
RETOOL_DIR=$SLIME_DIR/examples/retool

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export PYTHONPATH="$MEGATRON_DIR:$SELF_DIR:$RETOOL_DIR:$SLIME_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_NVLS_ENABLE=$( [ "${DRY:-0}" = 1 ] && echo 0 || has_nvlink)
export TENSORBOARD_DIR=$OUT_DIR/tb
mkdir -p "$OUT_DIR" "$TENSORBOARD_DIR" 2>/dev/null
source "$SLIME_DIR/scripts/models/qwen3-4B.sh" 2>/dev/null || source "$SELF_DIR/../../slime/scripts/models/qwen3-4B.sh"

case "$PARALLEL" in
  dp2) TP=1; ENGINE_GPUS=1 ;;   # 4B fits one 96 GB card; DP avoids TP all-reduce over PCIe
  tp2) TP=2; ENGINE_GPUS=2 ;;   # closer to the original TP=2 (exercises TP/SP + TP weight sync)
  *) echo "PARALLEL must be dp2|tp2"; exit 2 ;;
esac

CKPT_ARGS=(
  --hf-checkpoint "$HF_CKPT"
  --ref-load "$REF_LOAD"
  --load "$SAVE" --save "$SAVE"
  --save-interval "$SAVE_INTERVAL"
  --no-save-optim --no-save-rng
  --rotary-base 5000000
)
[ -f "$SAVE/latest_checkpointed_iteration.txt" ] && CKPT_ARGS+=(--no-load-optim --no-load-rng)

ROLLOUT_ARGS=(
  --prompt-data "$PROMPT_DATA"
  --input-key prompt --label-key label
  $( [ "$APPLY_CHAT_TEMPLATE" = 1 ] && echo --apply-chat-template )
  --rollout-shuffle
  --reward-key score
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "$ROLLOUT_BATCH"
  --n-samples-per-prompt "$N_SAMPLES"
  --rollout-max-response-len "$MAX_RESP_LEN"
  --rollout-temperature 1
  --global-batch-size "$GLOBAL_BATCH"
  --balance-data
)

EVAL_ARGS=()
if [ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null; then
  EVAL_ARGS=(--eval-interval "$EVAL_INTERVAL" --eval-prompt-data aime "$EVAL_DATA"
             --n-samples-per-eval-prompt "$N_EVAL_SAMPLES" --eval-max-response-len "$EVAL_MAX_RESP_LEN" --eval-top-p 1
             --skip-eval-before-train)
fi

PERF_ARGS=(
  --tensor-model-parallel-size "$TP"
  $( [ "$TP" -gt 1 ] && echo --sequence-parallel )
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size
  --log-probs-chunk-size 1024
  --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
)

GRPO_ARGS=(
  --advantage-estimator grpo
  --use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl
  --entropy-coef 0.00
  --eps-clip 0.2 --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
  --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
  --optimizer adam --lr 1e-6 --lr-decay-style constant
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine "$ENGINE_GPUS"
  --sglang-mem-fraction-static "$SGL_MEM_FRACTION"
)
[ -n "$SGL_ATTN_BACKEND" ] && SGLANG_ARGS+=(--sglang-attention-backend "$SGL_ATTN_BACKEND")

LOG_ARGS=(--use-tensorboard --tb-project-name "$TENSORBOARD_DIR" --tb-experiment-name "retool-$RUN_TAG")

MISC_ARGS=(
  --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend "$ATTN_BACKEND"
  $( [ "${DRY:-0}" = 1 ] || grad_accum_fusion_args )
)

CUSTOM_ARGS=(
  --custom-generate-function-path "$GEN_MODULE.generate"
  --custom-rm-path "$GEN_MODULE.reward_func"
)

TRAIN_ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node "$NGPU" --colocate
  "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}"
  "${PERF_ARGS[@]}" "${EVAL_ARGS[@]}" "${SGLANG_ARGS[@]}" "${LOG_ARGS[@]}" "${MISC_ARGS[@]}" "${CUSTOM_ARGS[@]}"
  ${EXTRA_ARGS:-}
)

arl_log "retool_smoke: NGPU=$NGPU PARALLEL=$PARALLEL HF_CKPT=$HF_CKPT REF_LOAD=$REF_LOAD SAVE=$SAVE NUM_ROLLOUT=$NUM_ROLLOUT"
if [ "${DRY:-0}" = 1 ]; then print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"; exit 0; fi
for f in "$HF_CKPT/config.json" "$REF_LOAD" "$PROMPT_DATA"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
[ "$EVAL_INTERVAL" -gt 0 ] && { [ -e "$EVAL_DATA" ] || { echo "missing $EVAL_DATA"; exit 2; }; }
trap stop_ray EXIT
start_ray "$NGPU" || exit 4
t0=$(date +%s)
run_train "${TRAIN_ARGS[@]}"
rc=$?
arl_log "train.py exit=$rc after $(( $(date +%s) - t0 ))s"
du -sh "$SAVE" 2>/dev/null
exit $rc
