#!/usr/bin/env bash
# r2_wandb.sh —— 在 Mac 上运行：把路线 ②（FinQA-Open、ScienceWorld）的全部训练传到 wandb，并给还在跑的训练开实时转发。
#   bash tools/wandb_r2/r2_wandb.sh            # 全部做一遍（可以放心重复运行：传过的步不会重传）
#   bash tools/wandb_r2/r2_wandb.sh status     # 看每条的进度
#   bash tools/wandb_r2/r2_wandb.sh stop       # 停掉实时转发
# 密钥只由你自己输入：没登录时脚本会调用 `wandb login`，由你在终端里粘贴；脚本不接收、不保存、不打印密钥。
# 训练机地址不写在仓库里：读 ~/.wandb_kit/r2_host（一行："主机 端口"）。兼容 macOS 自带的 bash 3.2。
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
KIT=$REPO/tools/wandb_kit; RELAY=$REPO/tools/relay; RUNS_FILE=$HERE/runs.txt
SRC=$REPO/agentic_rl_route2_finqa_open/results/runs
WK=$HOME/.wandb_kit; BF=$WK/r2_backfill; DATA=$BF/data; STATE=$BF/state; LOGS=$BF/logs
VENV=${R2_VENV:-$HOME/.venvs/wandb}; PY=$VENV/bin/python
REMOTE_ROOT=${REMOTE_ROOT:-/root/autodl-tmp/arl/r2/ckpt}
cmd=${1:-all}
say() { printf '%s\n' "$*"; }
rows() { grep -v '^#' "$RUNS_FILE" | grep -v '^[[:space:]]*$'; }
host_port() { HOST=; PORT=22; if [ -s "$WK/r2_host" ]; then read -r HOST PORT < "$WK/r2_host"; fi; PORT=${PORT:-22}; }
ssh_ok() { [ -n "$HOST" ] && ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=15 "root@$HOST" 'echo ssh-ok' 2>/dev/null | grep -q ssh-ok; }
live_names() { rows | awk -F'|' -v p="$1" '$2=="live" && $3==p {printf "%s ", $1}'; }
live_groups() { rows | awk -F'|' '$2=="live" {print $3 "|" $4}' | sort -u; }

if [ "$cmd" = status ]; then
  for f in "$STATE"/*.json; do [ -f "$f" ] || continue
    "$PY" - "$f" <<'PYEOF'
import json, sys, os
d = json.load(open(sys.argv[1]))
print("%-34s 已传到第 %s 步（%s）" % (os.path.basename(sys.argv[1])[:-5], d.get("pushed_max"), d.get("mode") or "在线"))
PYEOF
  done
  for pg in $(live_groups); do RUNS="$(live_names "${pg%%|*}")" bash "$RELAY/relay_all.sh" status; done 2>/dev/null | sort -u
  exit 0
fi
if [ "$cmd" = stop ]; then
  for pg in $(live_groups); do RUNS="$(live_names "${pg%%|*}")" bash "$RELAY/relay_all.sh" stop; done; exit 0
fi

mkdir -p "$DATA" "$STATE" "$LOGS"
# ---- 1. Python 环境与 wandb 包
if [ ! -x "$PY" ]; then
  say "创建虚拟环境 $VENV …"
  PY3=/opt/homebrew/bin/python3.12; [ -x "$PY3" ] || PY3=$(command -v python3)
  "$PY3" -m venv "$VENV" || { say "建虚拟环境失败"; exit 2; }
fi
"$PY" -c 'import wandb' 2>/dev/null || "$VENV/bin/pip" install -q wandb || { say "安装 wandb 失败"; exit 2; }
# ---- 2. 登录（密钥由你自己输入）
if [ "${R2_SKIP_LOGIN:-0}" = 1 ]; then rc=0; else "$PY" "$KIT/sidecar.py" --check; rc=$?; fi   # R2_SKIP_LOGIN=1 只用于离线自测
if [ $rc -eq 1 ]; then
  say ""; say ">>> 这台 Mac 还没有登录 wandb。下面会运行 wandb login：到 https://wandb.ai/authorize 复制你自己的密钥，粘贴后回车（输入时不显示）。"
  "$VENV/bin/wandb" login || { say "登录没有完成，先停在这里"; exit 2; }
  "$PY" "$KIT/sidecar.py" --check; rc=$?
fi
[ $rc -eq 0 ] || { say "wandb 预检没有通过（返回 ${rc}），先停在这里；上面的提示说明了原因"; exit 2; }
ENTITY=; APP=https://wandb.ai
if [ "${R2_SKIP_LOGIN:-0}" != 1 ]; then
  ENTITY=$("$PY" -c 'import wandb; v=wandb.Api(timeout=30).viewer; print(getattr(v,"entity",None) or getattr(v,"username",""))' 2>/dev/null)
  APP=$(cd "$KIT" && "$PY" -c 'import wkcommon; print(wkcommon.wandb_app_url())' 2>/dev/null) || APP=https://wandb.ai
  say "账号：${ENTITY:-?}    网页端：${APP}"
fi

# ---- 3. 训练机是否连得上（只有"已结束但不在仓库里的"和"实时转发"需要）
host_port; SSH=0
if ssh_ok; then SSH=1; say "训练机：ssh 免密可用"; else say "训练机：现在连不上（没开机、或 ~/.wandb_kit/r2_host 没写、或 ssh 密钥没配）——先传仓库里已有的，其余下次再运行本脚本补上"; fi

# ---- 4. 已结束的训练：整条上传
nok=0; nskip=0; nfail=0
while IFS='|' read -r id src project group job note; do
  case "$src" in
    repo*) n=${src#repo}; n=${n#:}; [ -n "$n" ] || n=$id; f=$SRC/$n/metrics_all.jsonl ;;
    remote) f=$DATA/$id.jsonl
      if [ $SSH -eq 1 ]; then scp -q -P "$PORT" -o BatchMode=yes "root@$HOST:$REMOTE_ROOT/$id/metrics_all.jsonl" "$f.tmp" < /dev/null 2>/dev/null && mv "$f.tmp" "$f"; fi ;;
    *) continue ;;
  esac
  if [ ! -s "$f" ]; then say "跳过 ${id}：还没有它的指标文件"; nskip=$((nskip+1)); continue; fi
  if "$PY" "$KIT/sidecar.py" --once --mode "${R2_MODE:-online}" --jsonl "$f" --project "$project" --run-id "$id" --name "$id" \
       --group "$group" --job-type "$job" --notes "$note" --tags "route2,$group" --state "$STATE/$id.json" \
       --wandb-dir "$BF/wandb" < /dev/null >> "$LOGS/$id.log" 2>&1; then
    say "已上传 $id  →  $project / $group"; nok=$((nok+1))
  else say "失败 ${id}（见 $LOGS/$id.log）"; nfail=$((nfail+1)); fi
done <<EOF_ROWS
$(rows)
EOF_ROWS
say "已结束的训练：成功 ${nok}，暂缺数据 ${nskip}，失败 $nfail"
# 12-04 那六条当时因为没登录写成了离线目录；现在已整条在线上传，旧的离线目录改名留档，避免以后误同步出重复数据
if [ $nfail -eq 0 ] && [ -d "$WK/sidecar_offline" ] && [ ! -e "$WK/sidecar_offline.superseded" ]; then
  mv "$WK/sidecar_offline" "$WK/sidecar_offline.superseded" && mv "$WK/sidecar" "$WK/sidecar.superseded" 2>/dev/null
fi

# ---- 5. 评测结果汇总表
"$PY" "$HERE/r2_evals.py" --repo "$REPO" ${R2_EVALS_ARGS:-} < /dev/null >> "$LOGS/_evals.log" 2>&1 && say "已上传评测汇总表  →  finrl-r2 / r2-eval-summary" || say "评测汇总表失败（见 $LOGS/_evals.log）"

# ---- 6. 还在跑和排队中的训练：实时转发（训练机关机后转发会一直重连，用 stop 停掉）
if [ $SSH -eq 1 ]; then
  for pg in $(live_groups); do
    p=${pg%%|*}; g=${pg##*|}
    names=$(rows | awk -F'|' -v p="$p" -v g="$g" '$2=="live" && $3==p && $4==g {printf "%s ", $1}')
    RUNS="$names" RELAY_PROJECT=$p RELAY_GROUP=$g REMOTE_ROOT=$REMOTE_ROOT bash "$RELAY/relay_all.sh" start -H "$HOST" -p "$PORT"
  done
else say "实时转发没有启动（训练机连不上）"; fi

say ""; say "去这里看（按 Group 分组）："
U=$(grep -h -o 'https://[^ ]*' "$LOGS"/*.log 2>/dev/null | grep '/finrl-r2' | grep -v '/runs/' | head -1)
say "  FinQA-Open  ：${U:-${APP}/${ENTITY:-<你的用户名>}/finrl-r2}"
say "  ScienceWorld：${APP}/${ENTITY:-<你的用户名>}/agentic-rl-sw"
