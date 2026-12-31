#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD:$PWD/env${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
: "${R2_RUN_ID:?}" "${R2_SECRET_PATH:?}" "${R2_CACHE_DIR:?}" "${R2_RUN_DIR:?}" "${R2_DATA_DIR:?}"
# L3 运行目录必须在 trusted 根内（rl/harness/runtime.py 拒绝根外；根外时 L3 100% infra_failure）。
export R2_RUNTIME_DIR="${R2_RUNTIME_DIR:-$PWD/runtime}"
# GPU 数 / 判分进程数：本机探测，已设置的环境变量优先（rl/autodl/hardware.py）。
eval "$(python -m rl.autodl.hardware --exports)"
export R2_CONDITION=${R2_CONDITION:-C-hi} SEED=${SEED:-42} R2_N=${R2_N:-8}
# v6（R2_TASKSET=v6）：检查点默认 2 份并存（R10/H13 H-d，需数据盘扩容后 disk.py 预算放行，不足即拒绝，不静默降级）；
# 低保真级默认 L1h（V48，rl/v6/fidelity.py）。v5 不受影响。
if [[ ${R2_TASKSET:-v5} == v6 ]]; then export R2_KEEP_CKPTS=${R2_KEEP_CKPTS:-2} R2_LO_LEVEL=${R2_LO_LEVEL:-L1h}; fi
# D8：本轮取消 C-proxy（launch 与奖励层也拒绝；这里尽早给出原因）。
if [[ $R2_CONDITION == C-proxy ]]; then echo 'C-proxy 本轮取消（INTEGRATION_BRIEF D8：一致性代理对 Rs/Lq 结构性失明，physics P5）' >&2; exit 2; fi
export R2_REWARD_LOG="$R2_RUN_DIR/rewards.jsonl"
# vLLM 0.11：top_p=1/top_k=-1 时不走 FlashInfer 采样；显式关闭，避免 base 环境里 sglang 带来的 flashinfer 版本被选中。
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
mkdir -p "$R2_RUN_DIR"
# launch 按运行目录状态决定续跑/从头重训（残留留档）/只做后处理（F1/F2，rl/autodl/run_state.py）；启动 verl 前检查 GPU/Ray 独占，
# 并给 verl 子进程设 RAY_ADDRESS=local、RAY_TMPDIR，冒烟时 VERL_LOGGING_LEVEL=INFO（F7/F8，见 launch.verl_env）。
python -m rl.autodl.launch "$@"
if [[ ${1:-} != --check && ${FULL_FINETUNE:-0} != 1 ]]; then
  python -m rl.autodl.export_adapter
fi
