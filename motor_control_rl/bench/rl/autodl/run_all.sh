#!/usr/bin/env bash
# 阶段入口（D11/D14）。所有阶段由 rl/autodl/pipeline.py 执行：幂等可续跑；结束（成功或失败）时先 collect，
# 再最多等 10 分钟后关机（/root/autodl-tmp/HOLD_SHUTDOWN 存在则暂停；R2_NO_SHUTDOWN=1 干跑）。
#   bash rl/autodl/run_all.sh check   # 启动前检查（resolve + CPU 实例化 + 判分预检），不关机
#   bash rl/autodl/run_all.sh smoke   # 4 步冒烟（含 kill→续跑、LoRA 同步、组内多样性、merge→serve→eval dev 每格 1 题；
#                                     #   R2_TASKSET=v6（v6.2）时不合并：运行时挂 LoRA 的 serve→eval）
#   bash rl/autodl/run_all.sh pilot   # pre(dev) → 先导 50 步 → pilot-post(dev) → 先导判据（v5：dev 配对 McNemar；v6.2：G1，见预注册）
#   bash rl/autodl/run_all.sh main    # 判据通过后：pre(test/ood) + 四条件 + post + 预算审计
#                                     #   （v5 可由人类决定后设 R2_PILOT_ACCEPTED=1；v6.2 没有人工放行：G1 为 underpowered 或 failed 即停止）
#   bash rl/autodl/run_all.sh seeds   # R2_EXTRA_SEEDS=43,44：C-hi/C-lo 追加种子训练 + post 评测
#   bash rl/autodl/run_all.sh all     # pilot，判据通过则自动 main
#   bash rl/autodl/run_all.sh collect # 只收集（同样会 collect 后关机）
# F14：除 check 外的阶段要求在 tmux/screen 或 nohup 下运行（SSH 断开的 SIGHUP 会杀掉前台 pipeline，训练子进程成孤儿、
# 之后既不 collect 也不关机）。前台终端直接运行会被拒绝；确需前台时设 R2_ALLOW_FOREGROUND=1。写法见 AUTODL_CHECKLIST.md。
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${R2_EXPERIMENT_DIR:?}" "${R2_DATA_DIR:?}"
export SEED=${SEED:-42}
export PYTHONPATH="$PWD:$PWD/env${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export R2_RUNTIME_DIR="${R2_RUNTIME_DIR:-$PWD/runtime}"   # 必须在 trusted 根内
stage=${1:-all}
if [[ ${R2_TASKSET:-v5} == v6 ]]; then
  # V68/红队 L-6：上机时测试用放行开关必须为空（R2_ALLOW_FOREGROUND 只放宽前台运行，除外）。Python 端 rl.v6.settings.check_bypass_env 再查一次。
  # v6.2：R2_PILOT_ACCEPTED 不再起任何作用——G1 为 underpowered 或 failed 时停止并保留记录，没有人工放行（rl.v6.stages.pilot_accepted
  # 见到它非空即拒绝）；这里除 collect 外的阶段一律提前拒绝，免得跑到 main 才报错。
  bad=$(env | grep -E '^R2_ALLOW_[A-Z_]*=.' | grep -v '^R2_ALLOW_FOREGROUND=' | cut -d= -f1 | tr '\n' ' ' || true)
  if [[ -n ${R2_PILOT_ACCEPTED:-} && $stage != collect ]]; then bad="$bad R2_PILOT_ACCEPTED"; fi
  if [[ -n ${bad// /} ]]; then
    echo "拒绝运行阶段 $stage：测试用放行开关非空：$bad" >&2
    echo "  R2_ALLOW_* 会关掉平台一致性/出题记录/token 计数等检查，只供云端测试；R2_PILOT_ACCEPTED 在 v6.2 下不再起任何作用" >&2
    echo "  （G1 为 underpowered 或 failed 时停止并保留记录；其他做法须修订预注册，修订须用户签字）。请 unset 后重跑。" >&2
    exit 4
  fi
fi
case "$stage" in
  check)
    export R2_RUN_DIR="${R2_RUN_DIR:-$R2_EXPERIMENT_DIR/check}" R2_CONDITION=${R2_CONDITION:-C-hi}
    bash rl/autodl/configs/run_condition.sh --check ;;
  smoke|pilot|main|seeds|all|collect|analysis|a1kl|a1curves)
    if [[ -t 0 && -z ${TMUX:-} && -z ${STY:-} && ${R2_ALLOW_FOREGROUND:-0} != 1 ]]; then
      echo "拒绝在前台终端运行阶段 $stage（SSH 断开会杀掉 pipeline，训练成孤儿、不 collect 不关机）。请用：" >&2
      echo "  tmux new -s r2 'bash rl/autodl/run_all.sh $stage'          # 断开后 tmux attach -t r2 回来" >&2
      echo "  或 nohup bash rl/autodl/run_all.sh $stage > /root/autodl-tmp/r2-$stage.nohup 2>&1 &" >&2
      echo "确需前台运行：R2_ALLOW_FOREGROUND=1 bash rl/autodl/run_all.sh $stage" >&2
      exit 3
    fi
    mkdir -p "$R2_EXPERIMENT_DIR"
    python -m rl.autodl.pipeline "$stage" 2>&1 | tee -a "$R2_EXPERIMENT_DIR/pipeline-$stage.log" ;;
  *) printf '%s\n' '阶段: check | smoke | pilot | main | seeds | all | collect | analysis | a1kl | a1curves'; exit 2 ;;
esac
