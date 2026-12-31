#!/usr/bin/env bash
# relay_all.sh: run on the Mac. Starts one relay_mac.sh per training run of route 2 in the background, so every
# run shows up on wandb while it trains. Runs that have not started yet simply wait (tail -F) until their file appears.
#
#   bash relay_all.sh start -H <host> -p <port>      # start all relays (safe to run again: running ones are kept)
#   bash relay_all.sh status                         # which relays are running, lines copied so far
#   bash relay_all.sh stop                           # stop all relays (sidecars flush first)
#
# Env: RUNS (space separated run names), RELAY_PROJECT [finrl-r2], RELAY_GROUP [r2-k3],
#      REMOTE_ROOT [/root/autodl-tmp/arl/r2/ckpt], RELAY_PYTHON [~/.venvs/wandb/bin/python if it exists, else python3]
# Needs: password-less ssh to the training machine and `wandb login` done once (see README_relay.md). No secrets here.
# Compatible with macOS bash 3.2.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-"finrl_train_T_k3_s1 finrl_train_S_k3_s1 finrl_train_SP_k3_s1 finrl_train_T_k3_s2 finrl_train_S_k3_s2 finrl_train_SP_k3_s2"}
PROJECT=${RELAY_PROJECT:-finrl-r2}; GROUP=${RELAY_GROUP:-r2-k3}
REMOTE_ROOT=${REMOTE_ROOT:-/root/autodl-tmp/arl/r2/ckpt}
DIR=${RELAY_LOCAL_DIR:-$HOME/.wandb_kit/relay}; LOGS=$DIR/logs; PIDS=$DIR/pids
if [ -z "${RELAY_PYTHON:-}" ]; then
  if [ -x "$HOME/.venvs/wandb/bin/python" ]; then RELAY_PYTHON=$HOME/.venvs/wandb/bin/python; else RELAY_PYTHON=python3; fi
fi
export RELAY_PYTHON
cmd=${1:-status}; [ $# -gt 0 ] && shift
HOST=${RELAY_HOST:-}; PORT=${RELAY_PORT:-22}
while getopts "H:p:" o; do case $o in H) HOST=$OPTARG ;; p) PORT=$OPTARG ;; *) sed -n '2,12p' "$0"; exit 0 ;; esac; done
mkdir -p "$LOGS" "$PIDS"

alive() { [ -f "$PIDS/$1.pid" ] && kill -0 "$(cat "$PIDS/$1.pid")" 2>/dev/null; }

case $cmd in
  start)
    [ -n "$HOST" ] || [ -n "${RELAY_SSH:-}" ] || { echo "usage: bash relay_all.sh start -H <host> -p <port>" >&2; exit 2; }
    if [ -z "${RELAY_SSH:-}" ]; then
      ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 "root@$HOST" 'echo ssh-ok' \
        || { echo "ssh 免密登录不通：先按 README_relay.md 第 1 节配置密钥（ssh-copy-id），再重试" >&2; exit 2; }
    fi
    for r in $RUNS; do
      if alive "$r"; then echo "已在运行：$r (pid $(cat "$PIDS/$r.pid"))"; continue; fi
      nohup bash "$HERE/relay_mac.sh" -H "${HOST:-x}" -p "$PORT" -r "$REMOTE_ROOT/$r/metrics_all.jsonl" -n "$r" \
        -P "$PROJECT" -g "$GROUP" >> "$LOGS/$r.log" 2>&1 < /dev/null &
      echo $! > "$PIDS/$r.pid"
      echo "已启动：$r (pid $!)，日志 $LOGS/$r.log"
    done
    ;;
  status)
    for r in $RUNS; do
      n=0; [ -f "$DIR/$r.jsonl" ] && n=$(( $(wc -l < "$DIR/$r.jsonl") ))
      if alive "$r"; then s=运行中; else s=未运行; fi
      echo "$r  $s  已拷贝 $n 行"
    done
    ;;
  stop)
    for r in $RUNS; do
      if alive "$r"; then
        p=$(cat "$PIDS/$r.pid"); kill -TERM "$p" 2>/dev/null
        i=0; while kill -0 "$p" 2>/dev/null && [ $i -lt 10 ]; do sleep 1; i=$((i + 1)); done
        if kill -0 "$p" 2>/dev/null; then pkill -TERM -P "$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; fi
        echo "已停止：$r"
      fi
      rm -f "$PIDS/$r.pid"
    done
    ;;
  *) sed -n '2,12p' "$0" ;;
esac
