#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD:$PWD/env${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export R2_RUNTIME_DIR="${R2_RUNTIME_DIR:-$PWD/runtime}"   # 必须在 trusted 根内
: "${R2_EVAL_OUT:?}" "${OPENAI_BASE_URL:?}" "${OPENAI_MODEL:?}" "${OPENAI_API_KEY:?}"
: "${R2_EVAL_STAGE:?}" "${SEED:?}" "${R2_BASE_SHA256:?基座实体内容摘要}" "${R2_RUN_ID:?运行身份}"
# 起点模型的标签（pre；v6 另有 pre-hi/pre-lo/pre-mf 三种提示变体）与原始基座的标签（raw-hi/raw-lo/raw-mf，v6.2 第三轮）没有 adapter，
# 其余标签必须给 adapter 摘要。这七个标签与 rl/autodl/eval_identity.py 的 NO_ADAPTER_LABELS（= PRE_LABELS + RAW_LABELS）逐项对应
# （v6.2 修 v6.1 缺陷：此前 pre-hi 在这里被要求 adapter 摘要）。raw-* 只在 R2_TASKSET=v6 下可用（评测身份把关）。
case "$R2_EVAL_STAGE" in
  pre|pre-hi|pre-lo|pre-mf|raw-hi|raw-lo|raw-mf) ;;
  *) : "${R2_ADAPTER_SHA256:?适配器实体内容摘要}" ;;
esac
# 判分进程数按本机物理核探测（R2_EVAL_WORKERS 覆盖）；max-tokens 与训练 max_response_length 同源（defaults.json，1024）。
if [[ -z ${R2_EVAL_WORKERS:-} ]]; then
  R2_EVAL_WORKERS=$(python -c 'from rl.autodl.hardware import cpu_counts,usable_cores; import json; d=json.load(open("rl/autodl/configs/defaults.json"))["hardware"]; print(max(1,usable_cores(cpu_counts())-d["reserved_cores_extra"]))')
fi
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-$(python -c 'import json; print(json.load(open("rl/autodl/configs/defaults.json"))["max_response_length"])')}
# 服务地址只从环境读取；不写进配置/日志。服务须由外部可信监督进程启动。
# R2_EVAL_SPLITS：默认 dev test ood；D11 先导判据只评 dev（test 只在最终评测用一次）。
# R2_EVAL_LIMIT_PER_CELL：冒烟用（每格 1 题）；正式评测留空。
limit=()
if [[ -n ${R2_EVAL_LIMIT_PER_CELL:-} ]]; then limit=(--limit-per-cell "$R2_EVAL_LIMIT_PER_CELL"); fi
if [[ ${R2_TASKSET:-v5} == v6 ]]; then
  # v6（S5）：评测缓存与训练缓存分开（V36）；提示变体由 pipeline 给出（V35）；清单 rl/eval_sets_v6（AutoDL 上正式出题，V43）。
  : "${R2_EVAL_CACHE_DIR:?v6 评测缓存目录}"
  # v6.2：每题回答数 R2_EVAL_K（缺省 1）与采样温度 R2_EVAL_TEMPERATURE（缺省 0）透传给 rl.v6.eval。
  # 只接受预注册用到的取值：K 为 1 或 8；温度为 0 或 1.0。按字符串逐个比对（不做数值运算、不容忍空白或其他写法），
  # 温度的等价写法 0.0 / 1 归一成 0 / 1.0 后再传；其余一律报错退出，不静默回退到缺省值。
  case "${R2_EVAL_K:-1}" in
    1|8) samples_per_task="${R2_EVAL_K:-1}" ;;
    *) echo "非法 R2_EVAL_K: '${R2_EVAL_K:-}'（只接受 1 或 8）" >&2; exit 2 ;;
  esac
  case "${R2_EVAL_TEMPERATURE:-0}" in
    0|0.0) temperature=0 ;;
    1|1.0) temperature=1.0 ;;
    *) echo "非法 R2_EVAL_TEMPERATURE: '${R2_EVAL_TEMPERATURE:-}'（只接受 0 或 1.0）" >&2; exit 2 ;;
  esac
  # 口径只有两种：K=1 配温度 0（旧口径）、K=8 配温度 1.0（分布口径）。交叉组合不在预注册里，拒绝
  # （K=1 配温度 1.0 会按旧口径的行格式写出温度 1 的单答结果，下游会把它当成温度 0 的评测来读）。
  case "$samples_per_task/$temperature" in
    1/0|8/1.0) ;;
    *) echo "非法组合 R2_EVAL_K=$samples_per_task、R2_EVAL_TEMPERATURE=$temperature（只接受 1 配 0、8 配 1.0）" >&2; exit 2 ;;
  esac
  # 原始基座（raw-*，v6.2 第三轮）：背景项，只做原口径；不带 adapter。
  case "$R2_EVAL_STAGE" in
    raw-*)
      if [[ $samples_per_task != 1 ]]; then echo "原始基座的评测（$R2_EVAL_STAGE）只做原口径（R2_EVAL_K=1、温度 0）" >&2; exit 2; fi
      if [[ -n ${R2_ADAPTER_SHA256:-} ]]; then echo "原始基座的评测（$R2_EVAL_STAGE）不带 adapter" >&2; exit 2; fi ;;
  esac
  # K>1（分布口径那一遍）：一次请求生成 K 个回答、每个最多 max-tokens，缺省 60 秒在高并发下会超时；温度 1 下超时重发等于
  # 重新采样，而长回答更容易超时，会对长回答做选择。所以显式把单次请求超时放到客户端允许的上限 600 秒
  # （rl/harness/client.py）。K=1 那一遍不加这个参数，调用与 v6.1 相同。
  request_timeout=()
  if [[ $samples_per_task != 1 ]]; then request_timeout=(--timeout 600); fi
  # v6.2：adapter 由评测服务在运行时挂载（rl/autodl/serve.py），请求里的模型名决定用不用它——带 adapter 摘要的评测必须请求
  # LoRA 模块名（OPENAI_MODEL 等于 R2_LORA_NAME；pipeline.evaluate 会这样设置），不带 adapter 的评测不得请求它。
  # 否则评测身份登记的模型与实际被评的模型对不上（按服务名请求得到的是基座）。v6.1 是合并后起服务，没有这个问题。
  if [[ -n ${R2_ADAPTER_SHA256:-} ]]; then
    : "${R2_LORA_NAME:?带 adapter 的 v6 评测需要运行时 LoRA 的模块名}"
    if [[ $OPENAI_MODEL != "$R2_LORA_NAME" ]]; then
      echo "带 adapter 的 v6 评测必须请求 LoRA 模块 $R2_LORA_NAME（把 OPENAI_MODEL 设成它；按服务名请求评到的是基座）" >&2; exit 2
    fi
  elif [[ -n ${R2_LORA_NAME:-} && $OPENAI_MODEL == "$R2_LORA_NAME" ]]; then
    echo "不带 adapter 的 v6 评测不得请求 LoRA 模块 $R2_LORA_NAME" >&2; exit 2
  fi
  # R2_EVAL_SPLITS 未设置 → dev test ood；设置了但为空 → 报错（v6.2：调用方算出的待评 split 为空时不得退回"三个都评"，
  # test 只在最终评测用一次）。
  if [[ -n ${R2_EVAL_SPLITS+set} && -z ${R2_EVAL_SPLITS// /} ]]; then echo "R2_EVAL_SPLITS 已设置但为空" >&2; exit 2; fi
  for split in ${R2_EVAL_SPLITS:-dev test ood}; do
    case "$split" in dev|test|ood) ;; *) echo "非法 split: $split" >&2; exit 2 ;; esac
    R2_CACHE_DIR="$R2_EVAL_CACHE_DIR" python -m rl.v6.eval --eval-set "rl/eval_sets_v6/$split.json" --policy openai \
      --variant "${R2_EVAL_VARIANT:-hi}" --workers "$R2_EVAL_WORKERS" --max-tokens "$MAX_RESPONSE_LENGTH" \
      --samples-per-task "$samples_per_task" --temperature "$temperature" "${request_timeout[@]}" \
      --out "$R2_EVAL_OUT/$split" "${limit[@]}"
  done
  exit 0
fi
for split in ${R2_EVAL_SPLITS:-dev test ood}; do
  case "$split" in dev|test|ood) ;; *) echo "非法 split: $split" >&2; exit 2 ;; esac
  python rl/harness/eval.py --eval-set "rl/eval_sets/$split.json" --policy openai \
    --levels L1,L3 --workers "$R2_EVAL_WORKERS" --max-tokens "$MAX_RESPONSE_LENGTH" \
    --out "$R2_EVAL_OUT/$split" "${limit[@]}"
done
