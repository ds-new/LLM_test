#!/bin/bash
# run_sql_rl.sh -- multi-turn Text-to-SQL GRPO on slime, Qwen3-4B-Instruct-2507, groups A / B / C.
#
# Launch style = /root/autodl-tmp/arl/scripts/env/retool_smoke.sh (shared slime_launch_lib.sh):
#   * no pkill -9 / ray stop --force: isolated ray head (own ports + temp dir), every process it spawns
#     carries ARL_RAY_TAG; on exit only the tagged processes are stopped (stop_ray)
#   * no wandb: tensorboard + local logs; --attention-backend auto (flash is unavailable on sm_120)
#   * checkpoints are model-only (--no-save-optim --no-save-rng); all paths on the data disk
#
#   Detached (recommended):  bash /root/autodl-tmp/arl/scripts/env/run_job.sh -n sqlrl_A -- \
#                                env GROUP=A NUM_ROLLOUT=200 bash /root/autodl-tmp/arl/sqlrl/run_sql_rl.sh
#   Print config + command only:  DRY=1 GROUP=B bash run_sql_rl.sh      (DRY_RUN=1 is an alias)
#
# The three groups differ ONLY in sqlrl_group (reward); everything else is shared by construction
# (tests/test_run_script.py checks that the command lines are identical and the YAMLs differ only there).
#
# Parameters (env):
#   GROUP=A|B|C (required)  SEED=1234  NUM_ROLLOUT=200  SAVE_INTERVAL=20  EVAL_INTERVAL=20 (0 = no eval)
#   HF_CKPT   $ARL_ROOT/models/Qwen3-4B-Instruct-2507        REF_LOAD  ${HF_CKPT}_torch_dist
#   TRAIN_DATA spider_clean/train_nonempty.jsonl   VAL_DATA spider_clean/val_nonempty.jsonl   (v2, D6/D7)
#   OUT_DIR   $ARL_ROOT/ckpt/sqlrl_<GROUP>_s<SEED>   (SAVE=$OUT_DIR/dist, tb=$OUT_DIR/tb, yaml + command there)
#   ROLLOUT_BATCH=32 N_SAMPLES=8  MAX_TURNS=6 MAX_TOKENS_PER_TURN=1024 MAX_RESP_LEN=6144 MAX_CONTEXT_LEN=12288
#   LR=2e-6 (D3)  ADV_NORM=mean (D3)  KL_COEF=0  USE_TIS=0  SEGMENT=1 (D3: all groups split per turn)
#   PARALLEL=dp2|tp2  MAX_TOKENS_PER_GPU=16384  SGL_MEM_FRACTION=0.6  SGL_CONCURRENCY=256  OFFLOAD=1
#   RAY_PORT=26479 RAY_DASHBOARD_PORT=28365 RAY_CLIENT_PORT=20101 RAY_MIN/MAX_WORKER_PORT=22000/22999
#   (different from retool_smoke.sh's defaults so that a leftover ReTool head can never collide)
#   EXTRA_ARGS  appended verbatim to train.py's arguments
set -uo pipefail
[ "${DRY_RUN:-0}" = 1 ] && DRY=1
DRY=${DRY:-0}
GROUP=${GROUP:?set GROUP=A|B|C}
case "$GROUP" in A|B|C) ;; *) echo "GROUP must be A, B or C" >&2; exit 2;; esac

SQLRL_DIR=${SQLRL_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
ARL_ROOT=${ARL_ROOT:-${ARL:-/root/autodl-tmp/arl}}
SCRIPTS_DIR=${SCRIPTS_DIR:-$ARL_ROOT/scripts/env}
RAY_PORT=${RAY_PORT:-26479}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-28365}
RAY_CLIENT_PORT=${RAY_CLIENT_PORT:-20101}
RAY_MIN_WORKER_PORT=${RAY_MIN_WORKER_PORT:-22000}
RAY_MAX_WORKER_PORT=${RAY_MAX_WORKER_PORT:-22999}
[ "$DRY" = 1 ] && SKIP_ACTIVATE=1
# shellcheck disable=SC1091
source "$SCRIPTS_DIR/slime_launch_lib.sh"   # provides SLIME_DIR, MEGATRON_DIR, RUN_TAG, RAY_TMP and the start/stop helpers

# ----------------------------------------------------------------------------- parameters
SEED=${SEED:-1234}
NUM_ROLLOUT=${NUM_ROLLOUT:-200}            # training steps (one optimizer step per rollout)
SAVE_INTERVAL=${SAVE_INTERVAL:-20}
EVAL_INTERVAL=${EVAL_INTERVAL:-20}
DATA=$ARL_ROOT/data/spider_clean
HF_CKPT=${HF_CKPT:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}
REF_LOAD=${REF_LOAD:-${HF_CKPT}_torch_dist}
TRAIN_DATA=${TRAIN_DATA:-$DATA/train_nonempty.jsonl}
VAL_DATA=${VAL_DATA:-$DATA/val_nonempty.jsonl}
RUN_NAME=${RUN_NAME:-sqlrl_${GROUP}_s${SEED}}
OUT_DIR=${OUT_DIR:-$ARL_ROOT/ckpt/$RUN_NAME}
SAVE=${SAVE:-$OUT_DIR/dist}
STATE_DIR=${STATE_DIR:-$ARL_ROOT/state/train}

ROLLOUT_BATCH=${ROLLOUT_BATCH:-32}         # prompts per step
N_SAMPLES=${N_SAMPLES:-8}                  # trajectories per prompt (GRPO group)
MAX_TURNS=${MAX_TURNS:-6}
MAX_TOKENS_PER_TURN=${MAX_TOKENS_PER_TURN:-1024}
MAX_RESP_LEN=${MAX_RESP_LEN:-6144}         # all turns + tool outputs
MAX_CONTEXT_LEN=${MAX_CONTEXT_LEN:-12288}  # prompt (schema) + response
TEMPERATURE=${TEMPERATURE:-1.0}
LR=${LR:-2e-6}                             # D3
KL_COEF=${KL_COEF:-0}                      # 0 -> no --use-kl-loss (no ref forward)
USE_TIS=${USE_TIS:-0}
ADV_NORM=${ADV_NORM:-mean}                 # D3: same rule for all groups
SEGMENT=${SEGMENT:-1}                      # D3: one training sample per turn, all groups

PARALLEL=${PARALLEL:-dp2}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}
OFFLOAD=${OFFLOAD:-1}
SGL_MEM_FRACTION=${SGL_MEM_FRACTION:-0.6}
SGL_CONCURRENCY=${SGL_CONCURRENCY:-256}
ATTN_BACKEND=${ATTN_BACKEND:-auto}
SGL_ATTN_BACKEND=${SGL_ATTN_BACKEND:-}
NGPU=${NGPU:-$( [ "$DRY" = 1 ] && echo 2 || gpu_count)}

case "$PARALLEL" in
  dp2) TP=1; ENGINE_GPUS=1 ;;
  tp2) TP=2; ENGINE_GPUS=2 ;;
  *) echo "PARALLEL must be dp2|tp2" >&2; exit 2 ;;
esac
SEG_YAML=$( [ "$SEGMENT" = 1 ] && echo true || echo false )

mkdir -p "$OUT_DIR" "$OUT_DIR/tb" "$STATE_DIR"
STATUS_FILE=$STATE_DIR/${RUN_NAME}.status

# ----------------------------------------------------------------------------- hook config (YAML)
# slime copies every key onto args (slime/utils/arguments.py:2212-2218); the hooks read args.sqlrl_*.
CFG=$OUT_DIR/sqlrl_config.yaml
cat > "$CFG" <<EOF
sqlrl_group: "$GROUP"
sqlrl_max_turns: $MAX_TURNS
sqlrl_max_tokens_per_turn: $MAX_TOKENS_PER_TURN
sqlrl_db_root: null
sqlrl_schema_in_prompt: true
sqlrl_allow_text_submit: false
sqlrl_segment: $SEG_YAML
sqlrl_sql_timeout_s: 5.0
sqlrl_view_max_rows: 30
sqlrl_view_max_chars: 2000
sqlrl_score_max_rows: 100000
sqlrl_sql_workers: 16
sqlrl_r_correct: 1.0
sqlrl_r_wrong: 0.0
sqlrl_r_nosubmit: -0.1
sqlrl_b_exec: 0.02
sqlrl_b_phi: 0.045
sqlrl_c_lambda: 0.4
sqlrl_c_gamma: 1.0
sqlrl_c_phi_on_error: "zero"
sqlrl_adv_norm: "$ADV_NORM"
sqlrl_std_floor: 0.1
EOF

# ----------------------------------------------------------------------------- slime arguments
# shellcheck disable=SC1091
source "$SLIME_DIR/scripts/models/qwen3-4B-Instruct-2507.sh"   # MODEL_ARGS (rotary base 5e6)

CKPT_ARGS=(
  --hf-checkpoint "$HF_CKPT" --ref-load "$REF_LOAD"
  --load "$SAVE" --save "$SAVE" --save-interval "$SAVE_INTERVAL"
  --no-save-optim --no-save-rng
)
# resume from our own model-only checkpoint: optimizer/rng were not saved -> fresh optimizer
[ -f "$SAVE/latest_checkpointed_iteration.txt" ] && CKPT_ARGS+=(--no-load-optim --no-load-rng)

ROLLOUT_ARGS=(
  --prompt-data "$TRAIN_DATA" --input-key prompt --label-key label --metadata-key metadata
  --rollout-shuffle --rollout-seed "$SEED"
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "$ROLLOUT_BATCH" --n-samples-per-prompt "$N_SAMPLES"
  --global-batch-size $((ROLLOUT_BATCH * N_SAMPLES))          # counts rollouts, not segments (dp_schedule.py)
  --rollout-max-response-len "$MAX_RESP_LEN" --rollout-max-context-len "$MAX_CONTEXT_LEN"
  --rollout-temperature "$TEMPERATURE" --rollout-top-p 1.0
  --reward-key score
  --balance-data
  --sglang-server-concurrency "$SGL_CONCURRENCY"
)

CUSTOM_ARGS=(
  --custom-generate-function-path generate_sql.generate
  --custom-rm-path rewards.reward_sql
  --custom-reward-post-process-path rewards.reward_post_process
  --custom-rollout-log-function-path rewards.rollout_log
  --custom-config-path "$CFG"
)

EVAL_ARGS=()
if [ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null; then
  EVAL_ARGS=(--eval-interval "$EVAL_INTERVAL" --eval-prompt-data val "$VAL_DATA"
             --n-samples-per-eval-prompt 1 --eval-temperature 0 --eval-top-p 1
             --eval-max-response-len "$MAX_RESP_LEN" --eval-reward-key correct)
fi

PERF_ARGS=(
  --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size 1 --context-parallel-size 1
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU" --log-probs-chunk-size 1024
)
[ "$TP" -gt 1 ] && PERF_ARGS+=(--sequence-parallel)

GRPO_ARGS=(--advantage-estimator grpo --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28)
if [ "$KL_COEF" != "0" ]; then GRPO_ARGS+=(--use-kl-loss --kl-loss-coef "$KL_COEF" --kl-loss-type low_var_kl); fi
if [ "$USE_TIS" = "1" ]; then GRPO_ARGS+=(--use-tis); fi

OPTIMIZER_ARGS=(--optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98)
if [ "$OFFLOAD" = "1" ]; then
  OPTIMIZER_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
fi

SGLANG_ARGS=(--rollout-num-gpus-per-engine "$ENGINE_GPUS" --sglang-mem-fraction-static "$SGL_MEM_FRACTION")
[ -n "$SGL_ATTN_BACKEND" ] && SGLANG_ARGS+=(--sglang-attention-backend "$SGL_ATTN_BACKEND")

LOG_ARGS=(--use-tensorboard --tb-project-name "$OUT_DIR/tb" --tb-experiment-name "$RUN_NAME")

MISC_ARGS=(
  --seed "$SEED"
  --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend "$ATTN_BACKEND"
  $( [ "$DRY" = 1 ] || grad_accum_fusion_args )
)

TRAIN_ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node "$NGPU" --colocate
  "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${CUSTOM_ARGS[@]}" "${EVAL_ARGS[@]}"
  "${PERF_ARGS[@]}" "${GRPO_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${LOG_ARGS[@]}" "${MISC_ARGS[@]}"
  ${EXTRA_ARGS:-}
)

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONPATH="$MEGATRON_DIR:$SQLRL_DIR:$SLIME_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TENSORBOARD_DIR=$OUT_DIR/tb
export NCCL_NVLS_ENABLE=$( [ "$DRY" = 1 ] && echo 0 || has_nvlink)

{
  echo "run=$RUN_NAME group=$GROUP ngpu=$NGPU parallel=$PARALLEL seed=$SEED steps=$NUM_ROLLOUT tag=$RUN_TAG"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"
} > "$OUT_DIR/command.txt"

if [ "$DRY" = 1 ]; then
  cat "$CFG"
  echo "PYTHONPATH=$PYTHONPATH"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"
  exit 0
fi

for f in "$TRAIN_DATA" "$HF_CKPT/config.json" "$REF_LOAD" "$SLIME_DIR/train.py" "$SQLRL_DIR/generate_sql.py"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
[ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null && { [ -e "$VAL_DATA" ] || { echo "missing: $VAL_DATA" >&2; exit 2; }; }

finish() {
  local code=$?
  stop_ray
  if [ "$code" = 0 ]; then echo "completed $(date -Is)" > "$STATUS_FILE"; else echo "failed:$code $(date -Is)" > "$STATUS_FILE"; fi
  du -sh "$SAVE" 2>/dev/null
}
trap finish EXIT
echo "running pid=$$ tag=$RUN_TAG $(date -Is)" > "$STATUS_FILE"
arl_log "sqlrl: group=$GROUP NGPU=$NGPU PARALLEL=$PARALLEL HF_CKPT=$HF_CKPT SAVE=$SAVE NUM_ROLLOUT=$NUM_ROLLOUT"
start_ray "$NGPU" || exit 4
t0=$(date +%s)
run_train "${TRAIN_ARGS[@]}"
rc=$?
arl_log "train.py exit=$rc after $(( $(date +%s) - t0 ))s"
exit $rc
