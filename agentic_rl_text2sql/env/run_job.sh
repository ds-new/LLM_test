#!/bin/bash
# run_job.sh -- run one command as an ARL job in its own session/process group.
#
#   run_job.sh [-n NAME] [-C DIR] -- CMD [ARGS...]
#       Starts CMD detached (setsid + nohup), prints the JOB_ID and returns at
#       once. Output goes to $ARL_JOBS_DIR/<JOB_ID>/output.log.
#
# Job directory ($ARL_STATE/jobs/<JOB_ID>/):
#   status      starting | running | stopping | succeeded | failed | stopped
#               (job_status.sh reports "lost" when the wrapper died without
#                writing a final status)
#   exit_code   exit code of CMD (after it ends)
#   state.json  everything above + pid/pgid/start/end/cmd as JSON
#   pid, pgid   wrapper pid (= session leader = process-group id)
#   cmd.txt     shell-quoted command line
#   output.log  stdout+stderr of CMD
#
# Every process started by CMD inherits ARL_JOB_ID=<JOB_ID> in its environment,
# and stays in process group <pgid> unless it daemonizes itself (ray does);
# stop_job.sh uses both to clean up only our processes.
set -u
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_arl.sh
source "$SELF_DIR/lib_arl.sh"

usage() { sed -n '2,8p' "$0"; exit 2; }

# ------------------------------------------------------------ inner wrapper
if [ "${1:-}" = "--_inner" ]; then
  JOB_ID=$2
  DIR=$(arl_job_dir "$JOB_ID")
  echo $$ > "$DIR/pid"
  echo "$(arl_stat_field $$ 3)" > "$DIR/pgid"
  arl_now > "$DIR/start_ts"
  mapfile -d '' CMD < "$DIR/cmd.args0"
  WORKDIR=$(cat "$DIR/cwd")
  STOP_REQ=0
  on_signal() {
    STOP_REQ=1
    arl_write_job_state "$DIR" stopping "" "signal received"
  }
  trap on_signal TERM INT HUP
  arl_write_job_state "$DIR" running
  cd "$WORKDIR" || { arl_write_job_state "$DIR" failed 127 "cannot cd $WORKDIR"; exit 127; }
  "${CMD[@]}" >> "$DIR/output.log" 2>&1 < /dev/null &
  CHILD=$!
  echo "$CHILD" > "$DIR/child_pid"
  rc=0
  while :; do
    wait "$CHILD"; rc=$?
    # wait returns >128 when interrupted by a trapped signal; keep waiting
    # while the child is still alive.
    if arl_pid_alive "$CHILD"; then continue; fi
    break
  done
  if [ -f "$DIR/stop_requested" ] || [ "$STOP_REQ" = 1 ]; then
    arl_write_job_state "$DIR" stopped "$rc" "stopped on request"
  elif [ "$rc" = 0 ]; then
    arl_write_job_state "$DIR" succeeded 0
  else
    arl_write_job_state "$DIR" failed "$rc" "command exited with $rc"
  fi
  exit 0
fi

# ------------------------------------------------------------ launcher
NAME=job
WORKDIR=$PWD
while [ $# -gt 0 ]; do
  case "$1" in
    -n) NAME=$2; shift 2 ;;
    -C) WORKDIR=$2; shift 2 ;;
    --) shift; break ;;
    -h|--help) usage ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || usage
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad job name: $NAME" >&2; exit 2; }

mkdir -p "$ARL_JOBS_DIR"
JOB_ID="${NAME}-$(date +%Y%m%d-%H%M%S)-$$"
DIR=$(arl_job_dir "$JOB_ID")
mkdir -p "$DIR"
printf '%s\0' "$@" > "$DIR/cmd.args0"
printf '%q ' "$@" > "$DIR/cmd.txt"
echo "$WORKDIR" > "$DIR/cwd"
: > "$DIR/output.log"
arl_write_job_state "$DIR" starting

ARL_JOB_ID="$JOB_ID" ARL_JOB_DIR="$DIR" nohup setsid bash "$SELF_DIR/run_job.sh" --_inner "$JOB_ID" \
  > "$DIR/wrapper.log" 2>&1 < /dev/null &

# Wait (briefly) until the wrapper has registered itself.
for _ in $(seq 1 50); do
  [ -s "$DIR/pid" ] && [ "$(cat "$DIR/status" 2>/dev/null)" != starting ] && break
  sleep 0.1
done
ln -sfn "$DIR" "$ARL_JOBS_DIR/latest-$NAME"
echo "$JOB_ID"
