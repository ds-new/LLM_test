#!/bin/bash
# run_finrl.sh -- FinQA-Open agentic RL on slime (6 heterogeneous tools, call costs, potential Phi, per-step credit).
# DRAFT, not launched yet. Same launch conventions as v2 run_sql_rl2.sh (shared slime_launch_lib.sh, isolated Ray head
# with its own ports / temp dir, no pkill / ray stop, model-only checkpoints on the data disk).
#
#   Base-model smoke, sampling only (no training; calibrates the cost unit):
#       MODE=smoke_rollout bash run_finrl.sh
#   Training smoke (3 steps, full pipeline, step time + memory):  MODE=smoke_train CREDIT=step bash run_finrl.sh
#   Training:  bash $ARL_ROOT/scripts/env/run_job.sh -n finrl_step_s1 -- env MODE=train CREDIT=step SEED=1 bash run_finrl.sh
#   Print only: DRY=1 MODE=train bash run_finrl.sh
#
# Parameters (env):
#   MODE=smoke_rollout|smoke_train|train   CREDIT=traj|step   SEED=1   NUM_ROLLOUT (train 50; smoke_train 3; smoke_rollout 2)
#   K=3|1 (session size; data files ${SPLIT}_k${K}.jsonl)   DATA_DIR=$R2/data/finqa_open   PAGES=$DATA_DIR/pages.jsonl
#   ROLLOUT_BATCH=8 N_SAMPLES=8 (64 trajectories/step)   BUDGET=14 BUDGET_PER_EXTRA_Q=10
#   ARM=T|S|SP (shortcut, see below)   COST_UNIT=0.005 COST_SCALE=1.0 COSTS_JSON (tool -> units)
#   PROC_FORM=P2 PROC_SCALE=0.1 PROC_COEF=1.0 (c = coef*scale; used only when CREDIT=step; S arm: PROC_SCALE=0)
#   STEP_BASELINE=fit|phase   GAE_LAMBDA=1.0   FIT_USE_PHI=1   RIDGE_ALPHA=1.0   ADV_NORM=mean
#   MAX_TOKENS_PER_TURN=768  MAX_CONTEXT_LEN=12288  MAX_RESP_LEN=11264  MAX_TOKENS_PER_GPU=12288
#   LOSS_REDUCER=const|per_token|seq_mean  LOSS_NORM_TOKENS=1024  LR=2e-6  KL_COEF=0
#   EVAL_INTERVAL=10 (0 = none)  VAL_DATA=$DATA_DIR/val_k${K}_sub96.jsonl
#   WANDB_MODE=offline|online|disabled (default offline)   USE_WANDB=0|1 (slime native --use-wandb)
#   ALGO_DIR (work/algo code with stepcredit.py / step_slime.py)   FINRL_DIR (this directory)
#   v1.1 (all off by default; DESIGN section 13): R_WRONG=0.0 SUBMIT_STRICT=0|1 RECOVER=0|N  OVERLONG_SCALE=0|s OVERLONG_START=384 OVERLONG_END=0
#     TRACE_TEXT=0|1|2 TRACE_TEXT_EVERY=16  (evaluate such arms with the same RECOVER / OVERLONG_* in posteval_finrl.sh)
#   finrl_rob (H-r2-30): TRAIN_FAULT_P=0 (tool-fault prob. in RL sampling only; 0 = finrl_v11) TRAIN_FAULT_SEED=0
#   INIT_FROM= (SFT->RL: run dir of run_finsft.sh; REF_LOAD=$INIT_FROM/dist, HF_CKPT=$INIT_FROM/hf/iter<N>, N = latest
#     or INIT_STEP (then also --ref-ckpt-step N); RUN_NAME gets _sft<INIT_STEP>). Empty = base model (default).
#   $OUT_DIR/metrics_all.jsonl: one merged line per rollout step (train/* rollout/* eval/* perf/* credit/*),
#     written by fin_metrics_export.py (EXPORT=1); field table in DESIGN_R2.md §12.
#   Always written: $OUT_DIR/metrics.jsonl (one line per rollout step, flushed: FINRL_METRICS_JSONL),
#                   $OUT_DIR/trace/{trace,step_adv}.jsonl (TRACE=1), $OUT_DIR/tb (TensorBoard)
set -uo pipefail
[ "${DRY_RUN:-0}" = 1 ] && DRY=1
DRY=${DRY:-0}
MODE=${MODE:-train}
case "$MODE" in smoke_rollout|smoke_train|train) ;; *) echo "MODE must be smoke_rollout|smoke_train|train" >&2; exit 2 ;; esac
# ARM shortcut (D-r2-4): T = CREDIT=traj; S = CREDIT=step, no process reward; SP = CREDIT=step + P2 bonus (c=0.1, lambda 1)
ARM=${ARM:-}
case "$ARM" in
  "") ;;
  T) CREDIT=traj ;;
  S) CREDIT=step; PROC_SCALE=0 ;;
  SP) CREDIT=step; PROC_FORM=${PROC_FORM:-P2}; PROC_SCALE=${PROC_SCALE:-0.1} ;;
  *) echo "ARM must be T|S|SP" >&2; exit 2 ;;
esac
CREDIT=${CREDIT:-traj}
case "$CREDIT" in traj|step) ;; *) echo "CREDIT must be traj|step" >&2; exit 2 ;; esac

FINRL_DIR=${FINRL_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
R2=${R2:-$ARL_ROOT/r2}
ALGO_DIR=${ALGO_DIR:-$R2/algo/sqlrl2}
SCRIPTS_DIR=${SCRIPTS_DIR:-$ARL_ROOT/scripts/env}
RAY_PORT=${RAY_PORT:-26679}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-28565}
RAY_CLIENT_PORT=${RAY_CLIENT_PORT:-20301}
RAY_MIN_WORKER_PORT=${RAY_MIN_WORKER_PORT:-24000}
RAY_MAX_WORKER_PORT=${RAY_MAX_WORKER_PORT:-24999}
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
case "$MODE" in train) DEF_STEPS=50 ;; smoke_train) DEF_STEPS=3 ;; smoke_rollout) DEF_STEPS=2 ;; esac
NUM_ROLLOUT=${NUM_ROLLOUT:-$DEF_STEPS}
SAVE_INTERVAL=${SAVE_INTERVAL:-25}
EVAL_INTERVAL=${EVAL_INTERVAL:-$( [ "$MODE" = train ] && echo 10 || echo 0 )}
DATA_DIR=${DATA_DIR:-$R2/data/finqa_open}
PAGES=${PAGES:-$DATA_DIR/pages.jsonl}
DEF_SPLIT=$( [ "$MODE" = train ] && echo train || echo envdev )
TRAIN_DATA=${TRAIN_DATA:-$DATA_DIR/${DEF_SPLIT}_k${K}.jsonl}
VAL_DATA=${VAL_DATA:-$DATA_DIR/val_k${K}_sub96.jsonl}
# INIT_FROM = an SFT run dir of run_finsft.sh (holds dist/ = torch_dist and hf/ = HF export of the same weights):
# the policy starts from it (REF_LOAD -> initial Megatron weights; HF_CKPT -> SGLang engine + tokenizer). Empty = base.
# INIT_STEP= picks a saved SFT iteration (e.g. the epoch-1 save); default = dist/latest_checkpointed_iteration.txt.
INIT_FROM=${INIT_FROM:-}
INIT_STEP=${INIT_STEP:-}
if [ -n "$INIT_FROM" ]; then
  _init_it=$INIT_STEP
  [ -z "$_init_it" ] && [ -f "$INIT_FROM/dist/latest_checkpointed_iteration.txt" ] && \
    _init_it=$(tr -d '[:space:]' < "$INIT_FROM/dist/latest_checkpointed_iteration.txt")
  HF_CKPT=${HF_CKPT:-$INIT_FROM/hf/iter${_init_it:-LATEST}}
  REF_LOAD=${REF_LOAD:-$INIT_FROM/dist}
fi
HF_CKPT=${HF_CKPT:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}
REF_LOAD=${REF_LOAD:-${HF_CKPT}_torch_dist}
RUN_NAME=${RUN_NAME:-finrl_${MODE}_${ARM:-$CREDIT}${INIT_FROM:+_sft${INIT_STEP}}_k${K}_s${SEED}}
OUT_DIR=${OUT_DIR:-$R2/ckpt/$RUN_NAME}
SAVE=${SAVE:-$OUT_DIR/dist}
STATE_DIR=${STATE_DIR:-$R2/state/train}

ROLLOUT_BATCH=${ROLLOUT_BATCH:-8}
N_SAMPLES=${N_SAMPLES:-8}
BUDGET=${BUDGET:-14}
BUDGET_PER_EXTRA_Q=${BUDGET_PER_EXTRA_Q:-10}
MAX_TOKENS_PER_TURN=${MAX_TOKENS_PER_TURN:-768}
MAX_RESP_LEN=${MAX_RESP_LEN:-11264}
MAX_CONTEXT_LEN=${MAX_CONTEXT_LEN:-12288}
PROMPT_VARIANT=${PROMPT_VARIANT:-minimal}
COST_UNIT=${COST_UNIT:-0.005}
COST_SCALE=${COST_SCALE:-1.0}
COSTS_JSON=${COSTS_JSON:-}
JUDGE_REL=${JUDGE_REL:-0.01}
TEMPERATURE=${TEMPERATURE:-1.0}
LR=${LR:-2e-6}
KL_COEF=${KL_COEF:-0}
ADV_NORM=${ADV_NORM:-mean}
LOSS_REDUCER=${LOSS_REDUCER:-const}
LOSS_NORM_TOKENS=${LOSS_NORM_TOKENS:-1024}
TRACE=${TRACE:-1}
EXPORT=${EXPORT:-1}   # 1 = background fin_metrics_export.py -> $OUT_DIR/metrics_all.jsonl (the file the Mac relay follows)
STEP_BASELINE=${STEP_BASELINE:-fit}
PROC_COEF=${PROC_COEF:-1.0}
PROC_SCALE=${PROC_SCALE:-0.1}
PROC_FORM=${PROC_FORM:-P2}
GAE_LAMBDA=${GAE_LAMBDA:-1.0}
FIT_USE_PHI=${FIT_USE_PHI:-1}
RIDGE_ALPHA=${RIDGE_ALPHA:-1.0}
WANDB_MODE=${WANDB_MODE:-offline}
USE_WANDB=${USE_WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-agentic-rl-finqa}
WANDB_GROUP=${WANDB_GROUP:-r2}
if [ "$CREDIT" = step ] && [ "$LOSS_REDUCER" != const ]; then
  echo "CREDIT=step needs LOSS_REDUCER=const (per-token weights without length bias)" >&2; exit 2
fi

PARALLEL=${PARALLEL:-dp2}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-12288}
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
  echo "MAX_CONTEXT_LEN ($MAX_CONTEXT_LEN) > MAX_TOKENS_PER_GPU ($MAX_TOKENS_PER_GPU): a trajectory would exceed a micro-batch" >&2
  exit 2
fi

mkdir -p "$OUT_DIR" "$OUT_DIR/tb" "$STATE_DIR"
STATUS_FILE=$STATE_DIR/${RUN_NAME}.status

# ----------------------------------------------------------------------------- hook config (YAML)
case "$FIT_USE_PHI" in 1|true) FUP=true ;; *) FUP=false ;; esac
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
finrl_credit: "$CREDIT"
finrl_step_baseline: "$STEP_BASELINE"
finrl_proc_form: "$PROC_FORM"
finrl_proc_coef: $PROC_COEF
finrl_proc_scale: $PROC_SCALE
finrl_gae_lambda: $GAE_LAMBDA
finrl_fit_use_phi: $FUP
finrl_ridge_alpha: $RIDGE_ALPHA
finrl_v_target: "auto"
finrl_adv_norm: "$ADV_NORM"
finrl_std_floor: 0.1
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

CKPT_ARGS=(--hf-checkpoint "$HF_CKPT" --ref-load "$REF_LOAD")
[ -n "$INIT_FROM" ] && [ -n "$INIT_STEP" ] && CKPT_ARGS+=(--ref-ckpt-step "$INIT_STEP")
if [ "$MODE" != smoke_rollout ]; then
  CKPT_ARGS+=(--load "$SAVE" --save "$SAVE" --save-interval "$SAVE_INTERVAL" --no-save-optim --no-save-rng)
  [ -f "$SAVE/latest_checkpointed_iteration.txt" ] && CKPT_ARGS+=(--no-load-optim --no-load-rng)
fi

ROLLOUT_ARGS=(
  --prompt-data "$TRAIN_DATA" --input-key prompt --label-key label --metadata-key metadata
  --rollout-shuffle --rollout-seed "$SEED"
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "$ROLLOUT_BATCH" --n-samples-per-prompt "$N_SAMPLES"
  --global-batch-size $((ROLLOUT_BATCH * N_SAMPLES))
  --rollout-max-response-len "$MAX_RESP_LEN" --rollout-max-context-len "$MAX_CONTEXT_LEN"
  --rollout-temperature "$TEMPERATURE" --rollout-top-p 1.0
  --reward-key score
  --balance-data
  --sglang-server-concurrency "$SGL_CONCURRENCY"
)
[ "$MODE" = smoke_rollout ] && ROLLOUT_ARGS+=(--debug-rollout-only)

CUSTOM_ARGS=(
  --custom-generate-function-path fin_generate.generate
  --custom-rm-path fin_rewards.reward_fin
  --custom-reward-post-process-path fin_rewards.reward_post_process
  --custom-rollout-log-function-path fin_rewards.rollout_log
  --custom-eval-rollout-log-function-path fin_rewards.eval_rollout_log
  --custom-config-path "$CFG"
)
[ "$CREDIT" = step ] && CUSTOM_ARGS+=(--custom-advantage-function-path step_slime.token_advantages)
case "$LOSS_REDUCER" in
  const) CUSTOM_ARGS+=(--custom-pg-loss-reducer-function-path fin_loss_reducer.constant_denominator_reducer) ;;
  per_token) CUSTOM_ARGS+=(--calculate-per-token-loss) ;;
  seq_mean) ;;
  *) echo "LOSS_REDUCER must be const|per_token|seq_mean" >&2; exit 2 ;;
esac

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

OPTIMIZER_ARGS=(--optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98)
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
  "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${CUSTOM_ARGS[@]}" "${EVAL_ARGS[@]}"
  "${PERF_ARGS[@]}" "${GRPO_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${LOG_ARGS[@]}" "${MISC_ARGS[@]}"
  ${EXTRA_ARGS:-}
)

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONUNBUFFERED=1 WANDB_MODE CUDA_DEVICE_MAX_CONNECTIONS=1
# FINRL_DIR first: ALGO_DIR also holds v2 modules with generic names (episode.py, rewards.py, ...); ours are fin_*.
export PYTHONPATH="$MEGATRON_DIR:$FINRL_DIR:$SLIME_DIR:$ALGO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TENSORBOARD_DIR=$OUT_DIR/tb
export FINRL_LOSS_NORM_TOKENS=$LOSS_NORM_TOKENS
export FINRL_METRICS_JSONL=$OUT_DIR/metrics.jsonl
if [ "$TRACE" = 1 ]; then export FINRL_TRACE_DIR=$OUT_DIR/trace; else unset FINRL_TRACE_DIR; fi
TRAIN_FAULT_P=${TRAIN_FAULT_P:-0}; TRAIN_FAULT_SEED=${TRAIN_FAULT_SEED:-0}
python3 -c "import sys; p=float(sys.argv[1]); assert 0 <= p < 1" "$TRAIN_FAULT_P" 2>/dev/null || { echo "TRAIN_FAULT_P must be in [0,1): $TRAIN_FAULT_P" >&2; exit 2; }
export TRAIN_FAULT_P TRAIN_FAULT_SEED
export NCCL_NVLS_ENABLE=$( [ "$DRY" = 1 ] && echo 0 || has_nvlink)

{
  echo "run=$RUN_NAME init=${INIT_FROM:-base} hf=$HF_CKPT ref_load=$REF_LOAD mode=$MODE credit=$CREDIT k=$K proc_form=$PROC_FORM proc_scale=$PROC_SCALE gae_lambda=$GAE_LAMBDA cost_unit=$COST_UNIT ngpu=$NGPU seed=$SEED steps=$NUM_ROLLOUT train_fault_p=$TRAIN_FAULT_P train_fault_seed=$TRAIN_FAULT_SEED tag=$RUN_TAG"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"
} > "$OUT_DIR/command.txt"

EXPORT_CMD=(nice -n 19 python3 "$FINRL_DIR/fin_metrics_export.py" --tb "$OUT_DIR/tb" --hook "$FINRL_METRICS_JSONL"
            --out "$OUT_DIR/metrics_all.jsonl" --state "$OUT_DIR/.metrics_export_state.json"
            --stop-file "$OUT_DIR/.metrics_export_stop.$$" --ppid $$ --interval 15)

if [ "$DRY" = 1 ]; then
  cat "$CFG"
  [ "$EXPORT" = 1 ] && print_cmd "${EXPORT_CMD[@]}"
  echo "PYTHONPATH=$PYTHONPATH"
  echo "FINRL_LOSS_NORM_TOKENS=$FINRL_LOSS_NORM_TOKENS FINRL_TRACE_DIR=${FINRL_TRACE_DIR:-} FINRL_METRICS_JSONL=$FINRL_METRICS_JSONL"
  [ "$TRAIN_FAULT_P" != 0 ] && echo "TRAIN_FAULT_P=$TRAIN_FAULT_P TRAIN_FAULT_SEED=$TRAIN_FAULT_SEED"
  echo "WANDB_MODE=$WANDB_MODE"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"
  exit 0
fi

for f in "$TRAIN_DATA" "$PAGES" "$HF_CKPT/config.json" "$REF_LOAD" "$SLIME_DIR/train.py" "$FINRL_DIR/fin_generate.py"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
if [ -n "$INIT_FROM" ] && [ ! -f "$REF_LOAD/latest_checkpointed_iteration.txt" ]; then
  echo "INIT_FROM: $REF_LOAD is not a torch_dist checkpoint (no latest_checkpointed_iteration.txt)" >&2; exit 2
fi
if [ -n "$INIT_FROM" ] && [ -n "$INIT_STEP" ] && [ ! -d "$REF_LOAD/iter_$(printf %07d "$INIT_STEP")" ]; then
  echo "INIT_STEP=$INIT_STEP: no $REF_LOAD/iter_$(printf %07d "$INIT_STEP")" >&2; exit 2
fi
[ "$CREDIT" = step ] && { [ -f "$ALGO_DIR/stepcredit.py" ] && [ -f "$ALGO_DIR/step_slime.py" ] || { echo "missing stepcredit/step_slime in $ALGO_DIR" >&2; exit 2; }; }
[ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null && { [ -e "$VAL_DATA" ] || { echo "missing: $VAL_DATA" >&2; exit 2; }; }

finish() {
  local code=$?
  stop_ray
  if [ -n "${EXPORT_PID:-}" ]; then
    touch "$OUT_DIR/.metrics_export_stop.$$"
    for _ in $(seq 30); do kill -0 "$EXPORT_PID" 2>/dev/null || break; sleep 1; done
  fi
  if [ "$code" = 0 ]; then echo "completed $(date -Is)" > "$STATUS_FILE"; else echo "failed:$code $(date -Is)" > "$STATUS_FILE"; fi
  du -sh "$SAVE" 2>/dev/null
}
trap finish EXIT
echo "running pid=$$ tag=$RUN_TAG $(date -Is)" > "$STATUS_FILE"
arl_log "finrl: mode=$MODE credit=$CREDIT NGPU=$NGPU K=$K OUT=$OUT_DIR NUM_ROLLOUT=$NUM_ROLLOUT"
arl_log "finrl_rob: TRAIN_FAULT_P=$TRAIN_FAULT_P TRAIN_FAULT_SEED=$TRAIN_FAULT_SEED (rollout only; eval unperturbed)"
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
