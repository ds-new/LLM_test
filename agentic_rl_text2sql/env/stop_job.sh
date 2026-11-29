#!/bin/bash
# stop_job.sh JOB_ID [GRACE_SECONDS]
#
# Stops ONLY the processes of one ARL job:
#   1. members of the job's process group (recorded by run_job.sh), and
#   2. processes whose environment contains ARL_JOB_ID=<JOB_ID> (this catches
#      daemonized children such as ray's gcs_server / raylet / workers and the
#      SGLang servers they start).
# SIGTERM first, SIGKILL after GRACE_SECONDS (default 60) for the same set only.
# Never uses pkill/killall/ray stop; refuses pid 1, its own ancestors and
# anything whose command line looks like jupyter/sshd.
#
# DRY_RUN=1 lists the processes it would signal and exits.
set -u
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF_DIR/lib_arl.sh"

JOB_ID=${1:-}
GRACE=${2:-60}
[ -n "$JOB_ID" ] || { echo "usage: stop_job.sh JOB_ID [GRACE_SECONDS]" >&2; exit 2; }
DIR=$(arl_job_dir "$JOB_ID")
[ -d "$DIR" ] || { echo "no such job: $JOB_ID" >&2; exit 1; }
DIR=$(cd "$DIR" && pwd -P)
JOB_ID=$(basename "$DIR")

PGID=$(cat "$DIR/pgid" 2>/dev/null || true)
MYPGID=$(arl_stat_field $$ 3)
if [ -n "$PGID" ]; then
  if ! [[ "$PGID" =~ ^[0-9]+$ ]] || [ "$PGID" -le 1 ] || [ "$PGID" = "$MYPGID" ]; then
    echo "refusing suspicious pgid '$PGID'" >&2; PGID=""
  fi
fi
ENVKV="ARL_JOB_ID=$JOB_ID"

if [ "${DRY_RUN:-0}" = 1 ]; then
  arl_log "DRY_RUN: would signal:"
  for p in $(arl_collect_pids "$PGID" "$ENVKV" | sort -n | uniq); do
    printf '  %s  %s\n' "$p" "$(arl_proc_cmdline "$p" | cut -c1-150)"
  done
  exit 0
fi

touch "$DIR/stop_requested"
st=$(arl_job_effective_status "$DIR")
case "$st" in
  running|starting|stopping) arl_write_job_state "$DIR" stopping "" "stop_job.sh requested" ;;
esac

arl_terminate_tagged "$PGID" "$ENVKV" "$GRACE" 2>&1 | tee -a "$DIR/stop.log"

# Give the wrapper a moment to record the final state; if it was killed
# itself, record it here.
for _ in $(seq 1 10); do
  st=$(cat "$DIR/status" 2>/dev/null)
  case "$st" in succeeded|failed|stopped|lost) break ;; esac
  sleep 1
done
st=$(cat "$DIR/status" 2>/dev/null)
case "$st" in
  succeeded|failed|stopped|lost) ;;
  *) arl_write_job_state "$DIR" stopped "$(cat "$DIR/exit_code" 2>/dev/null)" "stopped by stop_job.sh (wrapper gone)" ;;
esac

if command -v nvidia-smi >/dev/null 2>&1; then
  arl_log "GPU compute processes still present (not necessarily ours):" | tee -a "$DIR/stop.log"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | tee -a "$DIR/stop.log"
fi
cat "$DIR/state.json"
