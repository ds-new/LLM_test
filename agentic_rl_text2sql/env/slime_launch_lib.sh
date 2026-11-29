#!/bin/bash
# slime_launch_lib.sh -- shared launcher pieces for sft_smoke.sh / retool_smoke.sh.
# Replaces the example scripts' "pkill -9 python / ray stop --force" with an
# isolated ray head (own ports, own temp dir, env tag) that is stopped by tag.
# Sourced, not executed.

ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
SCRIPTS_DIR=${SCRIPTS_DIR:-$ARL_ROOT/scripts/env}
# shellcheck disable=SC1091
source "$SCRIPTS_DIR/lib_arl.sh"
# shellcheck disable=SC1091
[ "${SKIP_ACTIVATE:-0}" = 1 ] || source "$ENV_ROOT/activate.sh"
SLIME_DIR=${SLIME_DIR:-$ENV_ROOT/src/slime}
MEGATRON_DIR=${MEGATRON_DIR:-$ENV_ROOT/src/Megatron-LM}

# Isolated ray: ports away from JupyterLab / AutoDL services (6006, 6008, 8888).
RAY_PORT=${RAY_PORT:-26379}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-28265}
RAY_CLIENT_PORT=${RAY_CLIENT_PORT:-20001}
RAY_MIN_WORKER_PORT=${RAY_MIN_WORKER_PORT:-21000}
RAY_MAX_WORKER_PORT=${RAY_MAX_WORKER_PORT:-21999}
RUN_TAG=${RUN_TAG:-arl-$(date +%m%d%H%M%S)-$$}
RAY_TMP=${RAY_TMP:-$ARL_ROOT/ray/${RUN_TAG: -8}}   # keep short: unix socket paths <108 chars

gpu_count() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .
  else
    nvidia-smi -L 2>/dev/null | grep -c '^GPU'
  fi
}

has_nvlink() { [ "$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)" -gt 0 ] && echo 1 || echo 0; }

# Start our own ray head. Every process it spawns inherits ARL_RAY_TAG.
start_ray() {
  local ngpu=$1
  mkdir -p "$RAY_TMP"
  export ARL_RAY_TAG="$RUN_TAG"
  export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
  export RAY_ADDRESS="127.0.0.1:$RAY_PORT"
  arl_log "starting ray head tag=$RUN_TAG port=$RAY_PORT dashboard=$RAY_DASHBOARD_PORT tmp=$RAY_TMP gpus=$ngpu"
  ray start --head --node-ip-address 127.0.0.1 --port "$RAY_PORT" \
    --dashboard-host 127.0.0.1 --dashboard-port "$RAY_DASHBOARD_PORT" \
    --ray-client-server-port "$RAY_CLIENT_PORT" \
    --min-worker-port "$RAY_MIN_WORKER_PORT" --max-worker-port "$RAY_MAX_WORKER_PORT" \
    --temp-dir "$RAY_TMP" --num-gpus "$ngpu" --disable-usage-stats
}

# Stop only the processes carrying our tag (ray daemons, workers, sglang servers).
stop_ray() {
  arl_log "stopping processes tagged ARL_RAY_TAG=$RUN_TAG"
  arl_terminate_tagged "" "ARL_RAY_TAG=$RUN_TAG" "${STOP_GRACE:-30}"
}

# Megatron flag for gradient-accumulation fusion: needs apex's extension.
grad_accum_fusion_args() {
  if python -c "import torch, fused_weight_gradient_mlp_cuda" >/dev/null 2>&1; then echo ""; else echo "--no-gradient-accumulation-fusion"; fi
}

# Run train.py either directly as the ray driver (default) or via `ray job submit`.
run_train() {
  local mode=${LAUNCH_MODE:-direct}
  cd "$SLIME_DIR" || return 1
  if [ "$mode" = submit ]; then
    local sid="${RUN_TAG}-job"
    local renv
    renv=$(printf '{"env_vars":{"PYTHONPATH":"%s","CUDA_DEVICE_MAX_CONNECTIONS":"1","NCCL_NVLS_ENABLE":"%s"}}' \
      "$PYTHONPATH" "${NCCL_NVLS_ENABLE:-0}")
    ray job submit --address "http://127.0.0.1:$RAY_DASHBOARD_PORT" --submission-id "$sid" \
      --runtime-env-json "$renv" -- python3 "$SLIME_DIR/train.py" "$@"
    ray job status --address "http://127.0.0.1:$RAY_DASHBOARD_PORT" "$sid" | tee /dev/stderr | grep -q SUCCEEDED
  else
    python3 "$SLIME_DIR/train.py" "$@"
  fi
}

print_cmd() { printf '%q ' "$@"; echo; }
