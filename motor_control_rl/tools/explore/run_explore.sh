#!/usr/bin/env bash
# run_explore.sh <data|sft|merge|probe|rl-hi|rl-lo|all> [--rl-steps N --min-free-gb G --serve-timeout S]；见 INTEGRATION.md
set -uo pipefail
STAGE=${1:?阶段}; shift; RL_STEPS=30 MIN_FREE_GB=${MIN_FREE_GB:-30} SERVE_TIMEOUT=${SERVE_TIMEOUT:-900}
while (($#)); do case $1 in --rl-steps) RL_STEPS=$2;; --min-free-gb) MIN_FREE_GB=$2;;
  --serve-timeout) SERVE_TIMEOUT=$2;; *) echo "未知参数 $1" >&2; exit 2;; esac; shift 2; done
ROOT=${ROOT:-/root/autodl-tmp/r2-sft} ENV_FILE=${ENV_FILE:-/root/autodl-tmp/r2-env61.sh}
BASE=${BASE:-/root/autodl-tmp/models/Qwen3-4B-Instruct-2507} TRUSTED=${TRUSTED:-/root/autodl-tmp/r2-deploy61/trusted}
DATA61=${DATA61:-/root/autodl-tmp/r2-data61} R2W=${R2W:-/root/autodl-tmp/r2base-prep/r2_to_wandb.py}
TOOLS=$ROOT/tools DATA=$ROOT/data ADAPTER=$ROOT/adapter MERGED=$ROOT/merged PROBE=$ROOT/probe RUNS=$ROOT/runs
WB=$ROOT/wandb LOGS=$ROOT/logs STATE=$ROOT/state
set +u; [[ -f $ENV_FILE ]] && source "$ENV_FILE"; set -u
# 盲法：TOTAL_STEPS=150，TEST/SAVE_FREQ=大数→不验证不存检查点（只剩第 0 步验证）；满 RL_STEPS 步由本脚本停
RL_TOTAL=${RL_TOTAL:-150} BIG=${BIG:-100000} RL_TIMEOUT_MIN=${RL_TIMEOUT_MIN:-150} POLL=${POLL:-30}
NVSMI=${NVSMI:-nvidia-smi} RAYPAT='raylet|gcs_server|ray::' PY=${PY:-python}
CMD_DATA=${CMD_DATA:-$PY $TOOLS/build_sft_data.py}; CMD_SFT=${CMD_SFT:-torchrun --nproc_per_node 2 $TOOLS/sft_train.py}
CMD_MERGE=${CMD_MERGE:-$PY $TOOLS/sft_merge.py}; CMD_PROBE=${CMD_PROBE:-$PY $TOOLS/sft_probe.py}
CMD_SERVE=${CMD_SERVE:-$PY -m rl.autodl.serve}; CMD_RL=${CMD_RL:-bash rl/autodl/configs/run_condition.sh}
export R2_TASKSET=${R2_TASKSET:-v6} MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-5120} R2_RUNTIME_DIR=${R2_RUNTIME_DIR:-$TRUSTED/runtime}
export WANDB_MODE=offline R2_SERVE_HOST=127.0.0.1 R2_SERVE_PORT=${R2_SERVE_PORT:-8011} OPENAI_MODEL=r2-explore
export OPENAI_API_KEY=${OPENAI_API_KEY:-explore} OPENAI_BASE_URL=http://127.0.0.1:${R2_SERVE_PORT:-8011}/v1
mkdir -p "$LOGS" "$STATE" "$WB"; PROG=$STATE/progress.log PG= RUN=
exec 9>"$STATE/lock"; flock -n 9 || { echo 已在运行 >&2; exit 2; }
echo $$ >"$STATE/run_explore.pid"; trap 'echo $? >"$STATE/run_explore.rc"' EXIT

note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$PROG"; }
die() { note "失败:$*"; return 1; }
need() { for f; do [[ -e $f ]] || { die "缺少 $f"; return 1; }; done; }
stopgrp() { [[ -n $PG ]] || return 0; kill -TERM -- -"$PG" 2>/dev/null
  for _ in $(seq 60); do kill -0 -- -"$PG" 2>/dev/null || break; sleep 1; done; kill -KILL -- -"$PG" 2>/dev/null; PG=; }
killrun() { for p in /proc/[0-9]*; do [[ ${p#/proc/} == "$$" ]] && continue  # 按 R2_RUN_DIR 匹配
    tr '\0' '\n' 2>/dev/null <"$p/environ" | grep -qxF "R2_RUN_DIR=$1" && kill -KILL "${p#/proc/}" 2>/dev/null; done; true; }
trap 'stopgrp; [[ -n $RUN ]] && killrun "$RUN"; note 收到信号; exit 130' INT TERM
precheck() { local i m busy free
  for i in 1 2 3 4 5 6 7; do busy=0
    for m in $($NVSMI --query-gpu=memory.used --format=csv,noheader,nounits || echo x); do
      [[ $m =~ ^[0-9]+$ ]] && ((m < ${GPU_IDLE_MB:-2048})) || busy=$m; done
    ((i < 7 && busy != 0)) && sleep 10 || break; done
  [[ $busy == 0 ]] || { die "GPU 忙 ${busy}MiB"; return 1; }
  pgrep -f "$RAYPAT" >/dev/null && { die "Ray 残留 $(pgrep -fd, "$RAYPAT")"; return 1; }
  free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9); ((free >= MIN_FREE_GB)) || die "磁盘余 ${free}G<${MIN_FREE_GB}G"; }
pj() { python3 -c "import json,sys;exec(sys.argv[1])" "$@" 2>/dev/null; }
sft_run() { local w=0 s=0 n=0 m=$ADAPTER/metrics.jsonl rc l
  ( cd "$TRUSTED" && exec setsid $CMD_SFT --model "$BASE" --data "$DATA/sft.jsonl" --out "$ADAPTER" --lr 1e-4 --epochs 1 \
      --resume auto --wandb-project r2-sft-explore ${SFT_ARGS:-} ) & PG=$!
  while kill -0 "$PG" 2>/dev/null; do sleep "$POLL"
    l=$(grep tok_s "$m" 2>/dev/null | tail -1); s=$(grep -o '"step": [0-9]*' <<<"$l" | tr -dc 0-9); s=${s:-0}
    if ((!w && s >= 20)); then w=1; note "sft 预热 $l"
      note "sft $(grep -o 'n=[0-9]* tpl_mismatch=[0-9]* loss_span#0=.\{0,160\}' "$LOGS/sft.log" | head -1)"; fi
    ((s >= n + 50)) && { n=$s; note "sft 步 $s"; }; done
  wait "$PG"; rc=$?; PG=; ((rc == 0)) || return $rc; need "$ADAPTER/sft_summary.json" || return
  note "sft $(head -c 200 "$ADAPTER/sft_summary.json" | tr -d '\n ')"
  cp -r "$ADAPTER"/wandb/offline-run-* "$WB"/ 2>/dev/null || note "sft 无 wandb"; }
probe_one() {  # 每格前 10 道预留训练题，不含 train-val
  local o=$PROBE/$1; shift; [[ -f $o/probe_summary.json ]] && return 0
  (cd "$TRUSTED" && $CMD_PROBE --out "$o" --n-tasks-per-cell 10 --no-val --samples 8 "$@" ${PROBE_ARGS:-}) || return
  note "probe ${o##*/} $(pj 'c=json.load(open(sys.argv[2]))["cells"];print({f:{k:round(c[f].get(k) or 0,3) for k in ("format_ok","L1h_pass","L3_pass","distinct_mean","copy_default")} for f in ("F-TUN","F-DES","F-EST") if f in c})' "$o/probe_summary.json")"; }
serve() {  # 模型 标签 变体...
  local m=$1 l=$2 t=0 rc=0 v todo=0; shift 2
  for v; do [[ -f $PROBE/$l-$v/probe_summary.json ]] || todo=1; done; ((todo)) || return 0
  ( cd "$TRUSTED" && R2_EVAL_MODEL_PATH=$m exec setsid $CMD_SERVE ) >"$LOGS/serve-$l.log" 2>&1 & PG=$!
  until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" >/dev/null; do
    kill -0 "$PG" 2>/dev/null || { PG=; die "vLLM 退出"; return 1; }
    ((t++ >= SERVE_TIMEOUT / 5)) && { stopgrp; die "vLLM 就绪超时"; return 1; }; sleep 5; done
  for v; do probe_one "$l-$v" --policy openai --variant "$v" || { rc=1; break; }; done
  stopgrp; note "vLLM 停 $l rc=$rc"; return $rc; }
rl_arm() { local cond=C-$1 run=$RUNS/rl-$1 t0=$SECONDS last=-1 s m r rc; RUN=$run
  ( export R2_CONDITION=$cond TOTAL_STEPS=$RL_TOTAL TEST_FREQ=$BIG SAVE_FREQ=$BIG R2_KEEP_CKPTS=1 MODEL_PATH=$MERGED \
      R2_RUN_DIR=$run R2_EXPERIMENT_DIR=$RUNS R2_RUN_ID=explore61b-sft-blind-$cond R2_DATA_DIR=$DATA61 R2_RAY_TMPDIR=/tmp/r2x-$1
    cd "$TRUSTED" && exec setsid $CMD_RL ) & PG=$!
  while kill -0 "$PG" 2>/dev/null; do sleep "$POLL"
    read -r s m r < <(pj '
import glob;d=sys.argv[2];s=m=0;R={}
for f in [d+"/rewards.jsonl"]+glob.glob(d+"/metrics/*.jsonl"):
 for l in open(f) if glob.os.path.exists(f) else []:
  try:x=json.loads(l)
  except ValueError:continue
  if "data" in x:m=max(m,x["step"])
  elif x.get("validation"):pass
  elif "kind" not in x:R.setdefault(x["step"],[]).append(x["reward"])
  elif x["kind"]=="seal":s=max(s,x["step"])
print(s,m,"%.3f"%(sum(R[s])/len(R[s])) if R.get(s) else "-")' "$run" || echo "0 0 -")
    ((s != last)) && { note "rl-$1 步 $s/$RL_STEPS 奖励 $r"; last=$s; }
    ((m >= RL_STEPS || s > RL_STEPS)) && { note "rl-$1 满 $RL_STEPS 步，停止"; break; }
    ((SECONDS - t0 > RL_TIMEOUT_MIN * 60)) && { stopgrp; killrun "$run"; die "rl-$1 超时"; return 1; }
  done
  if kill -0 "$PG" 2>/dev/null; then stopgrp; else wait "$PG"; rc=$?; PG=; killrun "$run"; die "rl-$1 退出 rc=$rc"; return 1; fi
  killrun "$run"; sleep 2; pgrep -f "$RAYPAT" >/dev/null && note "警告:Ray 残留"
  if [[ -f $R2W ]]; then $PY "$R2W" "$run" "explore-$cond" "$WB" || note "wandb 导出失败"; else note "无 r2_to_wandb.py"; fi; }
do_stage() { case $1 in
  data) need "$TOOLS/build_sft_data.py" || return
    (cd "$TRUSTED" && $CMD_DATA --out "$DATA" --k-tun 4 --k-des 1 --k-est 1 --reserve-per-cell 10 ${DATA_ARGS:-}) &&
      need "$DATA/sft.jsonl" && note "data $(tail -1 "$LOGS/data.log")";;
  sft) need "$BASE/config.json" "$DATA/sft.jsonl" || return; sft_run;;
  merge) need "$ADAPTER/adapter/adapter_config.json" || return; rm -rf "$MERGED"
    $CMD_MERGE --base "$BASE" --adapter "$ADAPTER/adapter" --out "$MERGED" && need "$MERGED/MERGE_INFO.json";;
  probe) need "$MERGED/MERGE_INFO.json" || return
    probe_one classical --policy classical && serve "$BASE" base hi && serve "$MERGED" sft hi lo mf;;
  rl-*) local v=${1#rl-}; need "$MERGED/MERGE_INFO.json" "$DATA61/manifest.json" "$DATA61/$v/train.parquet" || return; rl_arm "$v";;
  esac; }
run_stage() { local s=$1 log=$LOGS/$1.log rc
  [[ -f $STATE/DONE_$s ]] && { note "$s 已完成,跳过"; return 0; }
  rm -f "$STATE/FAILED_$s"; note "开始 $s（$log）"
  { precheck && do_stage "$s"; } >>"$log" 2>&1; rc=$?
  if ((rc)); then { echo "$s 失败 rc=$rc，日志 $log 末 50 行："; tail -50 "$log"; } >"$STATE/FAILED_$s"
    note "失败 $s rc=$rc（$STATE/FAILED_$s）"; exit 1; fi
  date -u +%FT%TZ >"$STATE/DONE_$s"; note "完成 $s"; }
case $STAGE in
  all) for s in data sft merge probe rl-hi rl-lo; do run_stage $s; done; date -u +%FT%TZ >"$STATE/DONE_all"; note "DONE_all";;
  data|sft|merge|probe|rl-hi|rl-lo) run_stage "$STAGE";;
  *) echo "未知阶段 $STAGE" >&2; exit 2;;
esac
