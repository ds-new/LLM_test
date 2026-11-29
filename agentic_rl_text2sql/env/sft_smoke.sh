#!/bin/bash
# sft_smoke.sh -- ReTool SFT (decision D1) on this machine, derived from
# slime@79aa41a8 examples/retool/retool_qwen3_4b_sft.sh with:
#   * no pkill / ray stop --force (isolated ray head, stopped by env tag)
#   * no wandb (tensorboard + local logs)
#   * all paths parameterized and on the data disk
#   * 2-GPU parallel layout (original: 8 GPUs, CP=2)
#   * model-only checkpoint (--no-save-optim) + HF export (--save-hf) for the RL step
# Run detached:  bash run_job.sh -n sft -- bash sft_smoke.sh
#
# Parameters (env) -- values marked [inferred] need on-machine adjustment:
#   HF_BASE      Qwen3-4B-Instruct-2507 HF dir
#   BASE_DIST    its Megatron torch_dist dir (created by convert step if missing)
#   SFT_DATA     ReTool-SFT parquet with a "messages" column (data agent output)
#   OUT_DIR      output root; SAVE=$OUT_DIR/sft_dist, SAVE_HF=$OUT_DIR/sft_hf
#   NUM_EPOCH=3, ROLLOUT_BATCH=128, GLOBAL_BATCH=128    (as the example: ~47 steps for ~2k samples)
#   NUM_ROLLOUT   optional cap on steps for a short smoke (e.g. 5)
#   MAX_TOKENS_PER_GPU=16384 [inferred]   TP=1 CP=1 [inferred for 2x96 GB]
#   ATTN_BACKEND=auto [inferred: FA2/FA3 not available on sm_120; TE picks cuDNN]
#   DRY=1        print the commands only
set -uo pipefail
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[ "${DRY:-0}" = 1 ] && SKIP_ACTIVATE=1
SCRIPTS_DIR=${SCRIPTS_DIR:-$SELF_DIR}
source "$SELF_DIR/slime_launch_lib.sh"

M=$ARL_ROOT/models
HF_BASE=${HF_BASE:-$M/Qwen3-4B-Instruct-2507}
BASE_DIST=${BASE_DIST:-$M/Qwen3-4B-Instruct-2507_torch_dist}
SFT_DATA=${SFT_DATA:-$ARL_ROOT/data/retool/ReTool-SFT/ReTool-SFT.parquet}
OUT_DIR=${OUT_DIR:-$ARL_ROOT/ckpt/retool_sft}
SAVE=${SAVE:-$OUT_DIR/sft_dist}
SAVE_HF=${SAVE_HF:-$OUT_DIR/sft_hf}
NUM_EPOCH=${NUM_EPOCH:-3}
ROLLOUT_BATCH=${ROLLOUT_BATCH:-128}
GLOBAL_BATCH=${GLOBAL_BATCH:-128}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}
TP=${TP:-1}; CP=${CP:-1}
ATTN_BACKEND=${ATTN_BACKEND:-auto}
NGPU=${NGPU:-$( [ "${DRY:-0}" = 1 ] && echo 2 || gpu_count)}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # never route local traffic through turbo
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_NVLS_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TENSORBOARD_DIR=$OUT_DIR/tb
mkdir -p "$OUT_DIR" "$TENSORBOARD_DIR" 2>/dev/null

source "$SLIME_DIR/scripts/models/qwen3-4B.sh" 2>/dev/null || source "$SELF_DIR/../../slime/scripts/models/qwen3-4B.sh"

# --- 0. HF -> torch_dist for the base model (once) ---------------------------
convert_base() {
  if [ -f "$BASE_DIST/latest_checkpointed_iteration.txt" ]; then echo "base torch_dist exists: $BASE_DIST"; return 0; fi
  local cmd=(python3 "$SLIME_DIR/tools/convert_hf_to_torch_dist.py" "${MODEL_ARGS[@]}"
             --hf-checkpoint "$HF_BASE" --rotary-base 5000000 --save "$BASE_DIST")
  print_cmd "${cmd[@]}"
  [ "${DRY:-0}" = 1 ] && return 0
  (cd "$SLIME_DIR" && CUDA_VISIBLE_DEVICES=${CONVERT_GPU:-0} "${cmd[@]}")
}

CKPT_ARGS=(
  --hf-checkpoint "$HF_BASE"
  --ref-load "$BASE_DIST"
  --load "$SAVE"            # resumes if $SAVE has a checkpoint, else starts from ref-load
  --save "$SAVE"
  --save-interval "${SAVE_INTERVAL:-1000}"   # final step is always saved
  --no-save-optim --no-save-rng                # model-only checkpoints (disk: decision D2)
  --save-hf "$SAVE_HF"
  --rotary-base 5000000
)
[ -f "$SAVE/latest_checkpointed_iteration.txt" ] && CKPT_ARGS+=(--no-load-optim --no-load-rng)

SFT_ARGS=(
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data "$SFT_DATA"
  --input-key messages
  --rollout-shuffle
  --num-epoch "$NUM_EPOCH"
  --rollout-batch-size "$ROLLOUT_BATCH"
  --global-batch-size "$GLOBAL_BATCH"
  --loss-type sft_loss
  --calculate-per-token-loss
  --disable-compute-advantages-and-returns
  --debug-train-only
)
[ -n "${NUM_ROLLOUT:-}" ] && SFT_ARGS+=(--num-rollout "$NUM_ROLLOUT")

PERF_ARGS=(
  --tensor-model-parallel-size "$TP"
  $( [ "$TP" -gt 1 ] && echo --sequence-parallel )
  --pipeline-model-parallel-size 1
  --context-parallel-size "$CP"
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --log-probs-chunk-size 1024
  --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
)

OPTIMIZER_ARGS=(
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
  --optimizer adam
  --lr 1e-5 --lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.1
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95
)

LOG_ARGS=(--use-tensorboard --tb-project-name "$TENSORBOARD_DIR" --tb-experiment-name "sft-$RUN_TAG")

MISC_ARGS=(
  --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend "$ATTN_BACKEND"
  $( [ "${DRY:-0}" = 1 ] || grad_accum_fusion_args )
)

TRAIN_ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node "$NGPU"
  "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${SFT_ARGS[@]}" "${OPTIMIZER_ARGS[@]}"
  "${PERF_ARGS[@]}" "${LOG_ARGS[@]}" "${MISC_ARGS[@]}" ${EXTRA_ARGS:-}
)

arl_log "sft_smoke: NGPU=$NGPU TP=$TP CP=$CP HF_BASE=$HF_BASE SFT_DATA=$SFT_DATA SAVE=$SAVE"
if [ "${DRY:-0}" = 1 ]; then
  convert_base; print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"; exit 0
fi
for f in "$HF_BASE/config.json" "$SFT_DATA"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
convert_base || { echo "conversion failed"; exit 3; }
trap stop_ray EXIT
start_ray "$NGPU" || exit 4
t0=$(date +%s)
run_train "${TRAIN_ARGS[@]}"
rc=$?
arl_log "train.py exit=$rc after $(( $(date +%s) - t0 ))s"
du -sh "$SAVE" "$SAVE_HF" 2>/dev/null
exit $rc
