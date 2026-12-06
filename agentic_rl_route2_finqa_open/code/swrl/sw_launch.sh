#!/bin/bash
# sw_launch.sh -- ScienceWorld SFT (KIND=sft) or RL (KIND=rl) on slime; called by run_swsft.sh / run_swrl.sh.
# Same conventions as finrl run_finsft.sh / run_finrl.sh: isolated Ray (own ports), no pkill / ray stop, model-only
# checkpoints, WANDB_MODE offline + $OUT_DIR/metrics_all.jsonl (finrl exporter) for the Mac relay; DRY=1 prints only.
# The environment pool (sw_server.py in sw_env) is started by this script and stopped on exit (own process group).
# Env: MODE=smoke|train  SEED=1  RUN_NAME  OUT_DIR  INIT_FROM / INIT_STEP (run dir with dist/ + hf/iterN)
#   TRAIN_DATA (rl: $R2/data/sw/sw_train.jsonl; sft: $R2/data/sw/sw_sft_tok.jsonl)  VAL_DATA ($R2/data/sw/sw_dev.jsonl)
#   NUM_ROLLOUT (rl train 100 / smoke 2; sft: NUM_EPOCH=3, smoke 3 steps)  SAVE_INTERVAL=20  EVAL_INTERVAL (10; smoke 0)
#   ROLLOUT_BATCH=16 N_SAMPLES=8 (rl; sft BATCH=64)  LR (rl 2e-6, sft 1e-5)  CREDIT=traj|step (T / S)  SW_BASELINE=phase
#   SW_WORKERS (= ROLLOUT_BATCH*N_SAMPLES, max 128)  SW_PORT=8765  MAX_TURN=256 MAX_CTX=12288  EXTRA_ARGS  USE_WANDB=0
set -uo pipefail
DRY=${DRY:-0}; KIND=${KIND:?KIND=rl|sft}; MODE=${MODE:-train}
SW_DIR=${SW_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}; R2=${R2:-$ARL_ROOT/r2}
FINRL_DIR=${FINRL_DIR:-$R2/finrl_v11}; ALGO_DIR=${ALGO_DIR:-$R2/algo/sqlrl2}
SCRIPTS_DIR=${SCRIPTS_DIR:-$ARL_ROOT/scripts/env}
RAY_PORT=${RAY_PORT:-26879}; RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-28765}; RAY_CLIENT_PORT=${RAY_CLIENT_PORT:-20501}
RAY_MIN_WORKER_PORT=${RAY_MIN_WORKER_PORT:-26000}; RAY_MAX_WORKER_PORT=${RAY_MAX_WORKER_PORT:-26599}
[ "$DRY" = 1 ] && SKIP_ACTIVATE=1
if [ -f "$SCRIPTS_DIR/slime_launch_lib.sh" ]; then source "$SCRIPTS_DIR/slime_launch_lib.sh"   # shellcheck disable=SC1091
elif [ "$DRY" = 1 ]; then SLIME_DIR=${SLIME_DIR:-/home/claude/arl/slime}; MEGATRON_DIR=/nonexistent; RUN_TAG=dry
  print_cmd() { printf '%q ' "$@"; echo; }
else echo "missing $SCRIPTS_DIR/slime_launch_lib.sh" >&2; exit 2; fi
source "$SW_DIR/sw_pool.sh"

SEED=${SEED:-1}; CREDIT=${CREDIT:-traj}; DATA=${DATA:-$R2/data/sw}
INIT_FROM=${INIT_FROM:-}; INIT_STEP=${INIT_STEP:-}
if [ -n "$INIT_FROM" ]; then
  it=$INIT_STEP; [ -z "$it" ] && [ -f "$INIT_FROM/dist/latest_checkpointed_iteration.txt" ] && it=$(tr -d '[:space:]' < "$INIT_FROM/dist/latest_checkpointed_iteration.txt")
  HF_CKPT=${HF_CKPT:-$INIT_FROM/hf/iter${it:-LATEST}}; REF_LOAD=${REF_LOAD:-$INIT_FROM/dist}
fi
HF_CKPT=${HF_CKPT:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}; REF_LOAD=${REF_LOAD:-${HF_CKPT}_torch_dist}
if [ "$KIND" = rl ]; then
  TRAIN_DATA=${TRAIN_DATA:-$DATA/sw_train.jsonl}; LR=${LR:-2e-6}; ROLLOUT_BATCH=${ROLLOUT_BATCH:-16}; N_SAMPLES=${N_SAMPLES:-8}
  DEF_STEPS=$( [ "$MODE" = smoke ] && echo 2 || echo 100 ); TAGN=${CREDIT/traj/T}; TAGN=${TAGN/step/S}
else
  TRAIN_DATA=${TRAIN_DATA:-$DATA/sw_sft_tok.jsonl}; LR=${LR:-1e-5}; ROLLOUT_BATCH=${BATCH:-64}; N_SAMPLES=1
  DEF_STEPS=$( [ "$MODE" = smoke ] && echo 3 || echo "" ); TAGN=sft
fi
NUM_ROLLOUT=${NUM_ROLLOUT:-$DEF_STEPS}; NUM_EPOCH=${NUM_EPOCH:-3}
EVAL_INTERVAL=${EVAL_INTERVAL:-$( [ "$MODE" = smoke ] && echo 0 || echo 10 )}; SAVE_INTERVAL=${SAVE_INTERVAL:-20}
VAL_DATA=${VAL_DATA:-$DATA/sw_dev.jsonl}; MAX_TURN=${MAX_TURN:-256}; MAX_CTX=${MAX_CTX:-12288}
RUN_NAME=${RUN_NAME:-sw_${MODE}_${TAGN}${INIT_FROM:+_init}_s${SEED}}; OUT_DIR=${OUT_DIR:-$R2/ckpt/$RUN_NAME}
SAVE=$OUT_DIR/dist; STATE_DIR=${STATE_DIR:-$R2/state/train}; STATUS_FILE=$STATE_DIR/$RUN_NAME.status
NEED_POOL=$( [ "$KIND" = rl ] || [ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null && echo 1 || echo 0 )
W=$(( ROLLOUT_BATCH * N_SAMPLES )); [ "$KIND" = sft ] && W=32; [ "$W" -gt 128 ] && W=128; SW_WORKERS=${SW_WORKERS:-$W}
WANDB_MODE=${WANDB_MODE:-offline}; USE_WANDB=${USE_WANDB:-0}; EXPORT=${EXPORT:-1}
NGPU=${NGPU:-$( [ "$DRY" = 1 ] && echo 2 || gpu_count)}
case "$(basename "$TRAIN_DATA")$(basename "$VAL_DATA")" in *test*) echo "test variations are not used" >&2; exit 2 ;; esac
mkdir -p "$OUT_DIR/tb" "$STATE_DIR"

source "$SLIME_DIR/scripts/models/qwen3-4B-Instruct-2507.sh"   # MODEL_ARGS
CKPT=(--hf-checkpoint "$HF_CKPT" --ref-load "$REF_LOAD" --load "$SAVE" --save "$SAVE" --save-interval "$SAVE_INTERVAL"
      --no-save-optim --no-save-rng --save-hf "$OUT_DIR/hf/iter{rollout_id}")
[ -n "$INIT_FROM" ] && [ -n "$INIT_STEP" ] && CKPT+=(--ref-ckpt-step "$INIT_STEP")
[ -f "$SAVE/latest_checkpointed_iteration.txt" ] && CKPT+=(--no-load-optim --no-load-rng)
GEN=(--custom-generate-function-path sw_generate.generate --custom-rm-path sw_rewards.reward_sw
     --custom-eval-rollout-log-function-path sw_rewards.eval_log
     --rollout-max-response-len "$MAX_CTX" --rollout-max-context-len "$MAX_CTX" --rollout-top-p 1.0
     --sglang-server-concurrency 256 --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.6)
if [ "$KIND" = rl ]; then
  STEPS=(--num-rollout "$NUM_ROLLOUT")
  MAIN=(--prompt-data "$TRAIN_DATA" --input-key prompt --label-key label --metadata-key metadata --rollout-shuffle
        --rollout-seed "$SEED" --rollout-batch-size "$ROLLOUT_BATCH" --n-samples-per-prompt "$N_SAMPLES"
        --global-batch-size "$W" --rollout-temperature 1.0 --reward-key score --balance-data
        --custom-reward-post-process-path sw_rewards.reward_post_process --custom-rollout-log-function-path sw_rewards.rollout_log
        --advantage-estimator grpo --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28
        --custom-pg-loss-reducer-function-path fin_loss_reducer.constant_denominator_reducer
        --optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98)
  [ "$CREDIT" = step ] && MAIN+=(--custom-advantage-function-path step_slime.token_advantages)
else
  if [ -n "$NUM_ROLLOUT" ]; then STEPS=(--num-rollout "$NUM_ROLLOUT"); else STEPS=(--num-epoch "$NUM_EPOCH"); fi
  MAIN=(--rollout-function-path fin_sft.generate_rollout --eval-function-path slime.rollout.sglang_rollout.generate_rollout
        --prompt-data "$TRAIN_DATA" --input-key prompt --label-key label --metadata-key metadata --rollout-shuffle
        --rollout-seed "$SEED" --rollout-batch-size "$ROLLOUT_BATCH" --n-samples-per-prompt 1 --global-batch-size "$ROLLOUT_BATCH"
        --rollout-temperature 1.0 --loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns
        --disable-rewards-normalization --balance-data
        --optimizer adam --lr "$LR" --lr-decay-style cosine --min-lr "${MIN_LR:-1e-6}" --lr-warmup-fraction 0.1
        --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95)
fi
EVAL=()
[ "$EVAL_INTERVAL" -gt 0 ] 2>/dev/null && EVAL=(--eval-interval "$EVAL_INTERVAL" --eval-prompt-data dev "$VAL_DATA"
  --n-samples-per-eval-prompt 1 --eval-temperature 0 --eval-top-p 1 --eval-max-response-len "$MAX_CTX" --eval-reward-key score)
PERF=(--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 --expert-model-parallel-size 1
      --expert-tensor-parallel-size 1 --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
      --use-dynamic-batch-size --max-tokens-per-gpu 16384 --log-probs-chunk-size 1024
      --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
LOG=(--use-tensorboard --tb-project-name "$OUT_DIR/tb" --tb-experiment-name "$RUN_NAME")
[ "$USE_WANDB" = 1 ] && LOG+=(--use-wandb --wandb-mode "$WANDB_MODE" --wandb-dir "$OUT_DIR/wandb" --wandb-project agentic-rl-sw --wandb-group r5)
TRAIN_ARGS=(--actor-num-nodes 1 --actor-num-gpus-per-node "$NGPU" --colocate "${MODEL_ARGS[@]}" "${CKPT[@]}" "${STEPS[@]}"
  "${MAIN[@]}" "${GEN[@]}" "${EVAL[@]}" "${PERF[@]}" "${LOG[@]}" --seed "$SEED" --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend "${ATTN_BACKEND:-auto}"
  $( [ "$DRY" = 1 ] || grad_accum_fusion_args ) ${EXTRA_ARGS:-})

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost PYTHONUNBUFFERED=1 WANDB_MODE CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONPATH="$MEGATRON_DIR:$SW_DIR:$FINRL_DIR:$SLIME_DIR:$ALGO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TENSORBOARD_DIR=$OUT_DIR/tb SW_CREDIT=$CREDIT SW_BASELINE=${SW_BASELINE:-phase} SW_MAX_TURN_TOKENS=$MAX_TURN
export SW_METRICS_JSONL=$OUT_DIR/metrics.jsonl FINRL_METRICS_JSONL=$OUT_DIR/metrics.jsonl SW_TRACE_DIR=$OUT_DIR/trace
export FINRL_LOSS_NORM_TOKENS=${LOSS_NORM_TOKENS:-1024} NCCL_NVLS_ENABLE=$( [ "$DRY" = 1 ] && echo 0 || has_nvlink)
EXPORT_CMD=(nice -n 19 python3 "$FINRL_DIR/fin_metrics_export.py" --tb "$OUT_DIR/tb" --hook "$OUT_DIR/metrics.jsonl"
            --out "$OUT_DIR/metrics_all.jsonl" --state "$OUT_DIR/.metrics_export_state.json"
            --stop-file "$OUT_DIR/.metrics_export_stop.$$" --ppid $$ --interval 15)
{ echo "run=$RUN_NAME kind=$KIND mode=$MODE credit=$CREDIT init=${INIT_FROM:-base} workers=$SW_WORKERS tag=$RUN_TAG"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"; } > "$OUT_DIR/command.txt"
if [ "$DRY" = 1 ]; then
  echo "SW_URL=$SW_URL SW_CREDIT=$CREDIT workers=$SW_WORKERS need_pool=$NEED_POOL"; echo "PYTHONPATH=$PYTHONPATH"
  [ "$NEED_POOL" = 1 ] && sw_pool_start "$SW_WORKERS" "$OUT_DIR/sw_pool.log"
  [ "$EXPORT" = 1 ] && print_cmd "${EXPORT_CMD[@]}"
  print_cmd python3 "$SLIME_DIR/train.py" "${TRAIN_ARGS[@]}"; exit 0
fi
for f in "$TRAIN_DATA" "$HF_CKPT/config.json" "$REF_LOAD" "$SW_DIR/sw_server.py" "$FINRL_DIR/fin_sft.py"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
finish() {
  local code=$?
  stop_ray; sw_pool_stop
  [ -n "${EXPORT_PID:-}" ] && touch "$OUT_DIR/.metrics_export_stop.$$"
  if [ "$code" = 0 ]; then echo "completed $(date -Is)" > "$STATUS_FILE"; else echo "failed:$code $(date -Is)" > "$STATUS_FILE"; fi
}
trap finish EXIT
echo "running pid=$$ tag=$RUN_TAG $(date -Is)" > "$STATUS_FILE"
if [ "$NEED_POOL" = 1 ]; then sw_pool_start "$SW_WORKERS" "$OUT_DIR/sw_pool.log" || exit 3; echo "sw pool memory: $(sw_pool_mem)"; fi
if [ "$EXPORT" = 1 ]; then setsid "${EXPORT_CMD[@]}" >> "$OUT_DIR/metrics_export.log" 2>&1 < /dev/null & EXPORT_PID=$!; fi
start_ray "$NGPU" || exit 4
t0=$(date +%s); run_train "${TRAIN_ARGS[@]}"; rc=$?
arl_log "sw $KIND exit=$rc after $(( $(date +%s) - t0 ))s; pool memory $(sw_pool_mem)"
[ -f "$SW_METRICS_JSONL" ] && python3 -c 'import json,sys
r=[json.loads(l).get("finrl/sw_env_over_gen") for l in open(sys.argv[1])]; r=[x for x in r if x is not None]
r and print("SW_SPEED summary: rollouts=%d env/gen mean=%.3f max=%.3f (slowdown %.2fx, criterion <=2x)"%(len(r),sum(r)/len(r),max(r),1+sum(r)/len(r)))' "$SW_METRICS_JSONL"
exit $rc
