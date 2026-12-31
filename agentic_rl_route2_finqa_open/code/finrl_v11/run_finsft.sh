#!/bin/bash
# run_finsft.sh -- SFT arm: supervised fine-tuning of Qwen3-4B-Instruct-2507 on the K=3 oracle demonstrations (train
# split only), on slime, with in-training greedy evaluation on val_k${K}_sub96 through EXACTLY the RL arms' hooks
# (fin_generate / fin_rewards, same finrl_* environment config, same eval flags). DRAFT until the first smoke on GPU.
# Same launch conventions as run_finrl.sh: isolated Ray head with its own ports, no pkill / ray stop, model-only
# checkpoints on the data disk, WANDB_MODE offline, $OUT_DIR/metrics_all.jsonl for the Mac relay.
#
#   0) once, CPU (tokenizer only):  python3 fin_sft.py prepare --data $DATA_DIR/train_k3.jsonl \
#          --pages $DATA_DIR/pages.jsonl --model $HF_BASE --out $DATA_DIR/sft_tok_k3.jsonl
#   1) smoke (3 steps, 1 eval, saves dist + hf):  bash $ARL_ROOT/scripts/env/run_job.sh -n finsft_smoke -- \
#          env MODE=smoke bash $R2/finrl/run_finsft.sh
#   2) full:  bash $ARL_ROOT/scripts/env/run_job.sh -n finsft_k3_s1 -- env MODE=train SEED=1 bash $R2/finrl/run_finsft.sh
#   Print only:  DRY=1 MODE=train bash run_finsft.sh
#   SFT -> RL:   INIT_FROM=$R2/ckpt/finsft_train_k3_s1 ARM=SP bash run_finrl.sh   (see run_finrl.sh INIT_FROM)
#
# Parameters (env):
#   MODE=smoke|train  K=3  SEED=1  DATA_DIR=$R2/data/finqa_open  SFT_DATA=$DATA_DIR/sft_tok_k${K}.jsonl
#   VAL_DATA=$DATA_DIR/val_k${K}_sub96.jsonl   NUM_EPOCH=2   BATCH=64 (sessions per optimizer step = rollout batch)
#   NUM_ROLLOUT (overrides NUM_EPOCH; smoke default 3)   EVAL_INTERVAL (train 10, smoke 3; epoch ends always eval)
#   LR=1e-5 MIN_LR=1e-6 WARMUP_FRAC=0.1 (cosine)  WEIGHT_DECAY=0.1   SAVE_INTERVAL=1000 (= epoch ends + last step)
#   MAX_TOKENS_PER_GPU=16384  OFFLOAD=1  PARALLEL=dp2|tp2  SGL_MEM_FRACTION=0.6
#   Environment config for evaluation (must equal the RL arms; checked by tests/test_finsft.py):
#   BUDGET=14 BUDGET_PER_EXTRA_Q=10 MAX_TOKENS_PER_TURN=768 MAX_CONTEXT_LEN=12288 MAX_RESP_LEN=11264
#   PROMPT_VARIANT=minimal COST_UNIT=0.0126 COST_SCALE=1.0 COSTS_JSON JUDGE_REL=0.01
#   HF_BASE=$ARL_ROOT/models/Qwen3-4B-Instruct-2507  REF_LOAD=${HF_BASE}_torch_dist (initial weights)
#   OUT_DIR=$R2/ckpt/$RUN_NAME: dist/iter_NNNNNNN (torch_dist, model only), hf/iterN (HF export of the same save;
#     N = rollout id = Megatron iteration, saved at every epoch end and the last step), tb/, metrics.jsonl,
#     metrics_all.jsonl (EXPORT=1), finrl_config.yaml, command.txt
#   v1.1 eval switches (must equal the RL arms being compared): R_WRONG SUBMIT_STRICT RECOVER OVERLONG_SCALE OVERLONG_START OVERLONG_END
#     TRACE_TEXT (DESIGN section 13; all off by default)
#   WANDB_MODE=offline USE_WANDB=0 (api.wandb.ai is not reachable from the instance; the Mac relay pushes metrics_all)
set -uo pipefail
[ "${DRY_RUN:-0}" = 1 ] && DRY=1
DRY=${DRY:-0}
MODE=${MODE:-train}
case "$MODE" in smoke|train) ;; *) echo "MODE must be smoke|train" >&2; exit 2 ;; esac

FINRL_DIR=${FINRL_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
R2=${R2:-$ARL_ROOT/r2}
SCRIPTS_DIR=${SCRIPTS_DIR:-$ARL_ROOT/scripts/env}
# own Ray ports (run_finrl.sh uses 26679 / 28565 / 20301 / 24000-24999)
RAY_PORT=${RAY_PORT:-26779}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-28665}
RAY_CLIENT_PORT=${RAY_CLIENT_PORT:-20401}
RAY_MIN_WORKER_PORT=${RAY_MIN_WORKER_PORT:-25000}
RAY_MAX_WORKER_PORT=${RAY_MAX_WORKER_PORT:-25999}
[ "$DRY" = 1 ] && SKIP_ACTIVATE=1
if [ -f "$SCRIPTS_DIR/slime_launch_lib.sh" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPTS_DIR/slime_launch_lib.sh"   # SLIME_DIR, MEGATRON_DIR, RUN_TAG, RAY_TMP, start/stop helpers
elif [ "$DRY" = 1 ]; then
  SLIME_DIR=${SLIME_DIR:-/home/claude/arl/slime}
  MEGATRON_DIR=${MEGATRON_DIR:-/nonexistent/Megatron-LM}
  RUN_TAG=${RUN_TAG:-dry}
  print_cmd() { printf '%q ' "$@"; echo; }
else
  echo "missing $SCRIPTS_DIR/slime_launch_lib.sh" >&2
  exit 2
fi

# ----------------------------------------------------------------------------- parameters
SEED=${SEED:-1}
K=${K:-3}
DATA_DIR=${DATA_DIR:-$R2/data/finqa_open}
PAGES=${PAGES:-$DATA_DIR/pages.jsonl}
SFT_DATA=${SFT_DATA:-$DATA_DIR/sft_tok_k${K}.jsonl}
VAL_DATA=${VAL_DATA:-$DATA_DIR/val_k${K}_sub96.jsonl}
HF_BASE=${HF_BASE:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}
REF_LOAD=${REF_LOAD:-${HF_BASE}_torch_dist}
RUN_NAME=${RUN_NAME:-finsft_${MODE}_k${K}_s${SEED}}
OUT_DIR=${OUT_DIR:-$R2/ckpt/$RUN_NAME}
SAVE=${SAVE:-$OUT_DIR/dist}
SAVE_HF=${SAVE_HF:-$OUT_DIR/hf/iter{rollout_id}}   # slime formats {rollout_id}; one HF export per save
STATE_DIR=${STATE_DIR:-$R2/state/train}

NUM_EPOCH=${NUM_EPOCH:-2}
BATCH=${BATCH:-64}
case "$MODE" in smoke) DEF_STEPS=3; DEF_EVAL=3 ;; train) DEF_STEPS=; DEF_EVAL=10 ;; esac
NUM_ROLLOUT=${NUM_ROLLOUT:-$DEF_STEPS}
EVAL_INTERVAL=${EVAL_INTERVAL:-$DEF_EVAL}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
LR=${LR:-1e-5}
MIN_LR=${MIN_LR:-1e-6}
WARMUP_FRAC=${WARMUP_FRAC:-0.1}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.1}

# environment config used by the evaluation hooks -- identical to run_finrl.sh (except the COST_UNIT default, which
# the coordinator fixed at 0.0126 on 12-04; it only changes the logged score, not eval/val = correct)
BUDGET=${BUDGET:-14}
BUDGET_PER_EXTRA_Q=${BUDGET_PER_EXTRA_Q:-10}
MAX_TOKENS_PER_TURN=${MAX_TOKENS_PER_TURN:-768}
MAX_RESP_LEN=${MAX_RESP_LEN:-11264}
MAX_CONTEXT_LEN=${MAX_CONTEXT_LEN:-12288}
PROMPT_VARIANT=${PROMPT_VARIANT:-minimal}
COST_UNIT=${COST_UNIT:-0.0126}
COST_SCALE=${COST_SCALE:-1.0}
COSTS_JSON=${COSTS_JSON:-}
JUDGE_REL=${JUDGE_REL:-0.01}
EXPORT=${EXPORT:-1}
WANDB_MODE=${WANDB_MODE:-offline}
USE_WANDB=${USE_WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-agentic-rl-finqa}
WANDB_GROUP=${WANDB_GROUP:-r2}

PARALLEL=${PARALLEL:-dp2}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}
OFFLOAD=${OFFLOAD:-1}
SGL_MEM_FRACTION=${SGL_MEM_FRACTION:-0.6}
SGL_CONCURRENCY=${SGL_CONCURRENCY:-256}
ATTN_BACKEND=${ATTN_BACKEND:-auto}
NGPU=${NGPU:-$( [ "$DRY" = 1 ] && echo 2 || gpu_count)}
case "$PARALLEL" in
  dp2) TP=1; ENGINE_GPUS=1 ;;
  tp2) TP=2; ENGINE_GPUS=2 ;;
  *) echo "PARALLEL must be dp2|tp2" >&2; exit 2 ;;
esac
if [ "$MAX_CONTEXT_LEN" -gt "$MAX_TOKENS_PER_GPU" ]; then
  echo "MAX_CONTEXT_LEN ($MAX_CONTEXT_LEN) > MAX_TOKENS_PER_GPU ($MAX_TOKENS_PER_GPU)" >&2; exit 2
fi
case "$(basename "$SFT_DATA")" in *test_*|*val_*|*envdev_*) echo "SFT_DATA must be built from the train split: $SFT_DATA" >&2; exit 2 ;; esac

mkdir -p "$OUT_DIR" "$OUT_DIR/tb" "$STATE_DIR"
STATUS_FILE=$STATE_DIR/${RUN_NAME}.status

# ----------------------------------------------------------------------------- hook config (YAML)
# environment keys: same template as run_finrl.sh; credit keys are not used by the SFT arm (no RL reward post-process)
CFG=$OUT_DIR/finrl_config.yaml
R_WRONG=${R_WRONG:-0.0}   # v1.1: reward of a wrong submission (0.0 = v1.0; -0.1 = same as not submitting)
cat > "$CFG" <<EOF
finrl_pages_path: "$PAGES"
finrl_prompt_variant: "$PROMPT_VARIANT"
finrl_show_year: true
finrl_budget: $BUDGET
finrl_budget_per_extra_question: $BUDGET_PER_EXTRA_Q
finrl_max_tokens_per_turn: $MAX_TOKENS_PER_TURN
finrl_disabled_tools: ""
finrl_ablation_style: "remove"
finrl_r_correct: 1.0
finrl_r_wrong: $R_WRONG
finrl_r_nosubmit: -0.1
finrl_cost_unit: $COST_UNIT
finrl_cost_scale: $COST_SCALE
finrl_costs_json: '$COSTS_JSON'
finrl_cost_cap: 0.5
finrl_judge_rel: $JUDGE_REL
finrl_credit: "traj"
EOF
# v1.1 switches (DESIGN section 13). Defaults = v1.0; a finrl_* line is written only when a switch is on, so the
# default config / command line are byte-identical to v1.0.
RECOVER=${RECOVER:-0}
OVERLONG_START=${OVERLONG_START:-384}
OVERLONG_END=${OVERLONG_END:-0}
OVERLONG_SCALE=${OVERLONG_SCALE:-0}
TRACE_TEXT=${TRACE_TEXT:-0}
TRACE_TEXT_EVERY=${TRACE_TEXT_EVERY:-16}
SUBMIT_STRICT=${SUBMIT_STRICT:-0}
{
  [ "$SUBMIT_STRICT" != 0 ] && echo "finrl_submit_strict: $SUBMIT_STRICT"
  [ "$RECOVER" != 0 ] && echo "finrl_recover_nontool: $RECOVER"
  if [ "$OVERLONG_SCALE" != 0 ]; then
    echo "finrl_overlong_scale: $OVERLONG_SCALE"; echo "finrl_overlong_start: $OVERLONG_START"; echo "finrl_overlong_end: $OVERLONG_END"
  fi
  if [ "$TRACE_TEXT" != 0 ]; then echo "finrl_trace_text: $TRACE_TEXT"; echo "finrl_trace_text_every: $TRACE_TEXT_EVERY"; fi
  true
} >> "$CFG"

# ----------------------------------------------------------------------------- slime arguments
# shellcheck disable=SC1091
source "$SLIME_DIR/scripts/models/qwen3-4B-Instruct-2507.sh"   # MODEL_ARGS (rotary base 5e6)

CKPT_ARGS=(--hf-checkpoint "$HF_BASE" --ref-load "$REF_LOAD"
           --load "$SAVE" --save "$SAVE" --save-interval "$SAVE_INTERVAL" --no-save-optim --no-save-rng
           --save-hf "$SAVE_HF")
[ -f "$SAVE/latest_checkpointed_iteration.txt" ] && CKPT_ARGS+=(--no-load-optim --no-load-rng)

SFT_ARGS=(
  --rollout-function-path fin_sft.generate_rollout
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout
  --prompt-data "$SFT_DATA" --input-key prompt --label-key label --metadata-key metadata
  --rollout-shuffle --rollout-seed "$SEED"
  --rollout-batch-size "$BATCH" --n-samples-per-prompt 1 --global-batch-size "$BATCH"
  --loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns
  --disable-rewards-normalization
  --balance-data
)
if [ -n "$NUM_ROLLOUT" ]; then SFT_ARGS+=(--num-rollout "$NUM_ROLLOUT"); else SFT_ARGS+=(--num-epoch "$NUM_EPOCH"); fi

# rollout engines exist only for evaluation; these flags are the RL arms' (temperature is unused for training)
ROLLOUT_ARGS=(
  --rollout-max-response-len "$MAX_RESP_LEN" --rollout-max-context-len "$MAX_CONTEXT_LEN"
  --rollout-temperature 1.0 --rollout-top-p 1.0
  --sglang-server-concurrency "$SGL_CONCURRENCY"
)

CUSTOM_ARGS=(
  --custom-generate-function-path fin_generate.generate
  --custom-rm-path fin_rewards.reward_fin
  --custom-eval-rollout-log-function-path fin_rewards.eval_rollout_log
  --custom-config-path "$CFG"
)

EVAL_ARGS=()
if [ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null; then
  EVAL_ARGS=(--eval-interval "$EVAL_INTERVAL" --eval-prompt-data val "$VAL_DATA"
             --n-samples-per-eval-prompt 1 --eval-temperature 0 --eval-top-p 1
             --eval-max-response-len "$MAX_RESP_LEN" --eval-reward-key correct)
  [ "$MODE" = smoke ] && EVAL_ARGS+=(--skip-eval-before-train)   # the base model was evaluated in gpu_first
fi

PERF_ARGS=(
  --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size 1 --context-parallel-size 1
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU" --log-probs-chunk-size 1024
)
[ "$TP" -gt 1 ] && PERF_ARGS+=(--sequence-parallel)

OPTIMIZER_ARGS=(--optimizer adam --lr "$LR" --lr-decay-style cosine --min-lr "$MIN_LR" --lr-warmup-fraction "$WARMUP_FRAC"
                --weight-decay "$WEIGHT_DECAY" --adam-beta1 0.9 --adam-beta2 0.95)
if [ "$OFFLOAD" = "1" ]; then
  OPTIMIZER_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
fi

SGLANG_ARGS=(--rollout-num-gpus-per-engine "$ENGINE_GPUS" --sglang-mem-fraction-static "$SGL_MEM_FRACTION")

LOG_ARGS=(--use-tensorboard --tb-project-name "$OUT_DIR/tb" --tb-experiment-name "$RUN_NAME")
if [ "$USE_WANDB" = 1 ]; then
  LOG_ARGS+=(--use-wandb --wandb-mode "$WANDB_MODE" --wandb-dir "$OUT_DIR/wandb" --wandb-project "$WANDB_PROJECT"
             --wandb-group "$WANDB_GROUP")
fi

MISC_ARGS=(
  --seed "$SEED"
  --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend "$ATTN_BACKEND"
  $( [ "$DRY" = 1 ] || grad_accum_fusion_args )
)

TRAIN_ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node "$NGPU" --colocate
  "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${SFT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${CUSTOM_ARGS[@]}" "${EVAL_ARGS[@]}"
  "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${LOG_ARGS[@]}" "${MISC_ARGS[@]}"
  ${EXTRA_ARGS:-}
)

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONUNBUFFERED=1 WANDB_MODE CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONPATH="$MEGATRON_DIR:$FINRL_DIR:$SLIME_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TENSORBOARD_DIR=$OUT_DIR/tb
export FINRL_METRICS_JSONL=$OUT_DIR/metrics.jsonl
unset FINRL_TRACE_DIR
export NCCL_NVLS_ENABLE=$( [ "$DRY" = 1 ] && echo 0 || has_nvlink)

{
  echo "run=$RUN_NAME mode=$MODE k=$K epochs=$NUM_EPOCH steps=${NUM_ROLLOUT:-epochs} batch=$BATCH lr=$LR min_lr=$MIN_LR warmup=$WARMUP_FRAC cost_unit=$COST_UNIT ngpu=$NGPU seed=$SEED tag=$RUN_TAG"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"
} > "$OUT_DIR/command.txt"

EXPORT_CMD=(nice -n 19 python3 "$FINRL_DIR/fin_metrics_export.py" --tb "$OUT_DIR/tb" --hook "$FINRL_METRICS_JSONL"
            --out "$OUT_DIR/metrics_all.jsonl" --state "$OUT_DIR/.metrics_export_state.json"
            --stop-file "$OUT_DIR/.metrics_export_stop.$$" --ppid $$ --interval 15)

if [ "$DRY" = 1 ]; then
  cat "$CFG"
  [ "$EXPORT" = 1 ] && print_cmd "${EXPORT_CMD[@]}"
  echo "PYTHONPATH=$PYTHONPATH"
  echo "FINRL_METRICS_JSONL=$FINRL_METRICS_JSONL"
  echo "WANDB_MODE=$WANDB_MODE"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"
  exit 0
fi

for f in "$SFT_DATA" "$PAGES" "$HF_BASE/config.json" "$REF_LOAD" "$SLIME_DIR/train.py" "$FINRL_DIR/fin_sft.py"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
[ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null && { [ -e "$VAL_DATA" ] || { echo "missing: $VAL_DATA" >&2; exit 2; }; }

finish() {
  local code=$?
  stop_ray
  if [ -n "${EXPORT_PID:-}" ]; then
    touch "$OUT_DIR/.metrics_export_stop.$$"
    for _ in $(seq 30); do kill -0 "$EXPORT_PID" 2>/dev/null || break; sleep 1; done
  fi
  if [ "$code" = 0 ]; then echo "completed $(date -Is)" > "$STATUS_FILE"; else echo "failed:$code $(date -Is)" > "$STATUS_FILE"; fi
  du -sh "$SAVE" "$OUT_DIR/hf" 2>/dev/null
}
trap finish EXIT
echo "running pid=$$ tag=$RUN_TAG $(date -Is)" > "$STATUS_FILE"
arl_log "finsft: mode=$MODE NGPU=$NGPU K=$K OUT=$OUT_DIR steps=${NUM_ROLLOUT:-${NUM_EPOCH}ep} batch=$BATCH lr=$LR"
if [ "$EXPORT" = 1 ]; then
  setsid "${EXPORT_CMD[@]}" >> "$OUT_DIR/metrics_export.log" 2>&1 < /dev/null &
  EXPORT_PID=$!
fi
start_ray "$NGPU" || exit 4
t0=$(date +%s)
run_train "${TRAIN_ARGS[@]}"
rc=$?
arl_log "train.py exit=$rc after $(( $(date +%s) - t0 ))s"
exit $rc
