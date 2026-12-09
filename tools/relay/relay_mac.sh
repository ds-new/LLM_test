#!/usr/bin/env bash
# relay_mac.sh: run on the Mac. Follows ONE metrics JSONL on the training machine over ssh, appends it to a local
# copy, and lets wandb_kit's sidecar.py push the local copy to wandb.
#
#   bash relay_mac.sh -H <host> -p <port> -r <remote jsonl> -n <run name> [-P <wandb project>] [-g <group>]
#   (or the same through env: RELAY_HOST RELAY_PORT RELAY_REMOTE RELAY_RUN RELAY_PROJECT RELAY_GROUP)
#
# Never contains or asks for a password: ssh must already log in without prompting (key set up by the human,
# see README_relay.md). ssh runs with BatchMode=yes, so a missing key fails fast instead of hanging.
#
# No duplicates, no losses across disconnects: only complete lines are appended locally; after a disconnect it
# reconnects with `tail -n +<local line count + 1> -F <remote>`, i.e. resumes by line number. The sidecar keeps its
# own offset/step state (~/.wandb_kit/sidecar/<run>.json), so restarting this script is also safe.
#
# Options / env (defaults in brackets):
#   -H RELAY_HOST, -p RELAY_PORT [22], -u RELAY_USER [root], -r RELAY_REMOTE (absolute path of metrics_all.jsonl),
#   -n RELAY_RUN (also the wandb run id: letters, digits, - and _), -P RELAY_PROJECT [finrl-r2], -g RELAY_GROUP [],
#   -d RELAY_LOCAL_DIR [~/.wandb_kit/relay], -k WANDB_KIT dir holding sidecar.py [~/LLM_test/tools/wandb_kit],
#   RELAY_PYTHON [python3], RELAY_RETRY_SECS [10], RELAY_SSH_OPTS [extra ssh options],
#   RELAY_NO_SIDECAR=1 (only copy the file), RELAY_SIDECAR_ARGS (extra sidecar args, e.g. "--dry-run" / "--mode offline"),
#   RELAY_SSH (test hook: command used instead of "ssh ... user@host"; it gets the remote command as last argument),
#   RELAY_MAX_CONNECTS (test hook: stop after this many connections, 0 = forever).
# Compatible with macOS bash 3.2.
set -u

HOST=${RELAY_HOST:-}; PORT=${RELAY_PORT:-22}; RUSER=${RELAY_USER:-root}; REMOTE=${RELAY_REMOTE:-}
RUN=${RELAY_RUN:-}; PROJECT=${RELAY_PROJECT:-finrl-r2}; GROUP=${RELAY_GROUP:-}
LOCAL_DIR=${RELAY_LOCAL_DIR:-$HOME/.wandb_kit/relay}; KIT=${WANDB_KIT:-$HOME/LLM_test/tools/wandb_kit}
while getopts "H:p:u:r:n:P:g:d:k:h" o; do
  case $o in
    H) HOST=$OPTARG ;; p) PORT=$OPTARG ;; u) RUSER=$OPTARG ;; r) REMOTE=$OPTARG ;; n) RUN=$OPTARG ;;
    P) PROJECT=$OPTARG ;; g) GROUP=$OPTARG ;; d) LOCAL_DIR=$OPTARG ;; k) KIT=$OPTARG ;;
    *) sed -n '2,24p' "$0"; exit 0 ;;
  esac
done
PY=${RELAY_PYTHON:-python3}; RETRY=${RELAY_RETRY_SECS:-10}; MAXC=${RELAY_MAX_CONNECTS:-0}

die() { echo "relay: $*" >&2; exit 2; }
[ -n "$REMOTE" ] || die "remote path missing (-r or RELAY_REMOTE)"
[ -n "$RUN" ] || die "run name missing (-n or RELAY_RUN)"
case $RUN in *[!A-Za-z0-9_-]*) die "run name may only contain letters, digits, - and _" ;; esac
[ -n "${RELAY_SSH:-}" ] || [ -n "$HOST" ] || die "host missing (-H or RELAY_HOST)"
if [ "${RELAY_NO_SIDECAR:-0}" != 1 ] && [ ! -f "$KIT/sidecar.py" ]; then
  die "sidecar.py not found in $KIT (set -k or WANDB_KIT)"
fi

mkdir -p "$LOCAL_DIR" || die "cannot create $LOCAL_DIR"
LOCAL=$LOCAL_DIR/$RUN.jsonl
touch "$LOCAL"
log() { echo "[relay $(date '+%F %T')] $*" >&2; }

SIDECAR_PID=""
SSH_PID=""
READER_PID=""
FIFO=$LOCAL_DIR/.relay_fifo.$$
cleanup() {
  trap - INT TERM EXIT
  [ -n "$SSH_PID" ] && kill "$SSH_PID" 2>/dev/null
  [ -n "$READER_PID" ] && { wait "$READER_PID" 2>/dev/null; }
  rm -f "$FIFO"
  if [ -n "$SIDECAR_PID" ]; then
    kill -TERM "$SIDECAR_PID" 2>/dev/null   # sidecar flushes its buffer and saves state on SIGTERM
    wait "$SIDECAR_PID" 2>/dev/null
  fi
  log "stopped; local copy $LOCAL ($(( $(wc -l < "$LOCAL") )) lines)"
  exit 0
}
trap cleanup INT TERM EXIT

if [ "${RELAY_NO_SIDECAR:-0}" != 1 ]; then
  # shellcheck disable=SC2086
  "$PY" "$KIT/sidecar.py" --jsonl "$LOCAL" --project "$PROJECT" --run-id "$RUN" --name "$RUN" \
      ${GROUP:+--group "$GROUP"} --job-type train --interval 30 --hold-secs 300 ${RELAY_SIDECAR_ARGS:-} &
  SIDECAR_PID=$!
  log "sidecar pid $SIDECAR_PID -> project $PROJECT run $RUN"
fi

q_remote=$(printf '%q' "$REMOTE")
n_conn=0
while :; do
  have=$(( $(wc -l < "$LOCAL") ))
  rcmd="tail -n +$((have + 1)) -F $q_remote 2>/dev/null"
  n_conn=$((n_conn + 1))
  log "connect #$n_conn: resuming after line $have"
  # Only complete lines are written: read fails on a trailing fragment without newline, which is dropped here
  # and fetched again (whole) on the next connection. A FIFO gives both PIDs (bash 3.2 has no $! for >(...)).
  rm -f "$FIFO"; mkfifo "$FIFO" || die "mkfifo $FIFO failed"
  while IFS= read -r line; do printf '%s\n' "$line"; done < "$FIFO" >> "$LOCAL" &
  READER_PID=$!
  if [ -n "${RELAY_SSH:-}" ]; then
    # shellcheck disable=SC2086
    $RELAY_SSH "$rcmd" > "$FIFO" < /dev/null &
  else
    # shellcheck disable=SC2086
    ssh -p "$PORT" -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ConnectTimeout=20 \
        ${RELAY_SSH_OPTS:-} "$RUSER@$HOST" "$rcmd" > "$FIFO" < /dev/null &
  fi
  SSH_PID=$!
  wait "$SSH_PID"
  rc=$?
  SSH_PID=""
  wait "$READER_PID"   # the reader ends at EOF, after writing everything ssh delivered
  READER_PID=""
  log "connection ended (exit $rc); local copy has $(( $(wc -l < "$LOCAL") )) lines"
  if [ -n "$SIDECAR_PID" ] && ! kill -0 "$SIDECAR_PID" 2>/dev/null; then
    log "sidecar exited; stopping (see its messages above)"
    break
  fi
  [ "$MAXC" -gt 0 ] && [ "$n_conn" -ge "$MAXC" ] && break
  sleep "$RETRY"
done
cleanup
