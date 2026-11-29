#!/bin/bash
# watchdog.sh -- machine-side fallback "shut down if nobody is watching".
#
#   DRY_RUN=0|1 watchdog.sh --job JOB_ID   [options]   # arm after a job ends
#   DRY_RUN=0|1 watchdog.sh --idle                     # arm from now (no job)
#
# Rule (ARL_BRIEF section 4): once the watched job is no longer running
# (succeeded / failed / stopped / lost), wait GRACE seconds (default 1800 =
# 30 min). If during that time no *fresh* HOLD file exists, run `shutdown`.
#   * HOLD file: $ARL_ROOT/HOLD (override ARL_HOLD_FILE). "Fresh" means its
#     mtime is younger than HOLD_TTL seconds (default 7200 = 2 h), so the
#     decision agent renews it with `touch` on each patrol. A stale HOLD (the
#     agent disappeared) no longer blocks: the 30-minute countdown restarts
#     when the HOLD expires.
#   * While any other ARL job is running, the watchdog never shuts down.
#   * DRY_RUN must be given explicitly. DRY_RUN=1 prints "echo shutdown"
#     instead of shutting down and then exits.
#
# Options: --grace SEC  --hold-ttl SEC  --poll SEC  --start-timeout SEC
#          --shutdown-cmd "CMD" (default: shutdown)
# Files:   $ARL_STATE/watchdog.json (heartbeat), $ARL_STATE/watchdog.log,
#          $ARL_STATE/watchdog.lock (only one watchdog at a time),
#          $ARL_STATE/watchdog.disarm (touch to make the watchdog exit cleanly).
# Start it detached:  DRY_RUN=0 nohup setsid bash watchdog.sh --job J >/dev/null 2>&1 &
set -u
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF_DIR/lib_arl.sh"

JOB_ID=""
MODE=""
GRACE=${GRACE:-1800}
HOLD_TTL=${HOLD_TTL:-7200}
POLL=${POLL:-60}
START_TIMEOUT=${START_TIMEOUT:-600}
SHUTDOWN_CMD=${SHUTDOWN_CMD:-shutdown}
while [ $# -gt 0 ]; do
  case "$1" in
    --job) MODE=job; JOB_ID=$2; shift 2 ;;
    --idle) MODE=idle; shift ;;
    --grace) GRACE=$2; shift 2 ;;
    --hold-ttl) HOLD_TTL=$2; shift 2 ;;
    --poll) POLL=$2; shift 2 ;;
    --start-timeout) START_TIMEOUT=$2; shift 2 ;;
    --shutdown-cmd) SHUTDOWN_CMD=$2; shift 2 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
case "${DRY_RUN:-}" in
  0|1) ;;
  *) echo "watchdog.sh: set DRY_RUN=0 (really shut down) or DRY_RUN=1 (echo only) explicitly" >&2; exit 2 ;;
esac
[ -n "$MODE" ] || { echo "need --job JOB_ID or --idle" >&2; exit 2; }

mkdir -p "$ARL_STATE"
WD_LOG="$ARL_STATE/watchdog.log"
WD_JSON="$ARL_STATE/watchdog.json"
DISARM="$ARL_STATE/watchdog.disarm"
exec 9>"$ARL_STATE/watchdog.lock"
if ! flock -n 9; then
  echo "another watchdog holds $ARL_STATE/watchdog.lock; exiting" >&2
  exit 3
fi
rm -f "$DISARM"
log() { arl_log "[watchdog $$] $*" >> "$WD_LOG"; }

hold_age() {
  # prints age in seconds of HOLD, or -1 if absent
  if [ -e "$ARL_HOLD_FILE" ]; then
    echo $(( $(arl_now) - $(stat -c %Y "$ARL_HOLD_FILE") ))
  else
    echo -1
  fi
}

heartbeat() {
  local state=$1 job_status=$2 deadline=$3 hage=$4 others=$5
  {
    printf '{"pid":%s,"mode":%s,"job_id":%s,"state":%s,"job_status":%s,' \
      "$$" "$(arl_json_str "$MODE")" "$(arl_json_str "$JOB_ID")" "$(arl_json_str "$state")" "$(arl_json_str "$job_status")"
    printf '"deadline_ts":%s,"deadline":%s,"hold_age_s":%s,"hold_ttl_s":%s,"grace_s":%s,' \
      "${deadline:-null}" "$(arl_json_str "$( [ -n "$deadline" ] && arl_iso "$deadline")")" "$hage" "$HOLD_TTL" "$GRACE"
    printf '"other_running_jobs":%s,"dry_run":%s,"updated":%s}\n' \
      "$(arl_json_str "$others")" "${DRY_RUN}" "$(arl_json_str "$(arl_iso)")"
  } | arl_atomic_write "$WD_JSON"
}

log "start mode=$MODE job=$JOB_ID grace=$GRACE hold_ttl=$HOLD_TTL poll=$POLL dry_run=$DRY_RUN cmd=$SHUTDOWN_CMD"
T0=$(arl_now)
DEADLINE=""
if [ "$MODE" = idle ]; then DEADLINE=$(( T0 + GRACE )); fi
LAST_STATE=""

while :; do
  if [ -e "$DISARM" ]; then
    log "disarm file found; exiting without shutdown"
    heartbeat disarmed "" "" "$(hold_age)" ""
    rm -f "$DISARM"
    exit 0
  fi
  now=$(arl_now)
  jst="n/a"; jdir=""
  if [ "$MODE" = job ]; then
    jdir=$(arl_job_dir "$JOB_ID")
    if [ -d "$jdir" ]; then
      jst=$(arl_job_effective_status "$jdir")
    else
      jst=missing
      if [ $(( now - T0 )) -gt "$START_TIMEOUT" ]; then jst=lost; fi
    fi
  fi
  others=$(arl_any_job_running "$JOB_ID" | tr '\n' ' ')
  hage=$(hold_age)

  case "$jst" in
    running|starting|stopping|missing)
      state=watching_job; DEADLINE="" ;;
    *)
      # Job ended (or idle mode).
      if [ -z "$DEADLINE" ]; then
        end_ts=$now
        if [ "$MODE" = job ]; then end_ts=$(cat "$jdir/end_ts" 2>/dev/null || echo "$now"); fi
        # The countdown never starts before the watchdog itself was armed.
        [ "$end_ts" -lt "$T0" ] && end_ts=$T0
        DEADLINE=$(( end_ts + GRACE ))
        log "job $JOB_ID is $jst; countdown to $(arl_iso "$DEADLINE")"
      fi
      if [ -n "$others" ]; then
        state=other_jobs_running
        DEADLINE=$(( now + GRACE ))
      elif [ "$hage" -ge 0 ] && [ "$hage" -lt "$HOLD_TTL" ]; then
        state=held
        DEADLINE=$(( now + GRACE ))
      elif [ "$now" -ge "$DEADLINE" ]; then
        state=shutting_down
      else
        state=countdown
      fi
      ;;
  esac

  if [ "$state" != "$LAST_STATE" ]; then
    log "state=$state job_status=$jst hold_age=$hage others='$others' deadline=$( [ -n "$DEADLINE" ] && arl_iso "$DEADLINE")"
    LAST_STATE=$state
  fi
  heartbeat "$state" "$jst" "$DEADLINE" "$hage" "$others"

  if [ "$state" = shutting_down ]; then
    sync
    if [ "$DRY_RUN" = 1 ]; then
      log "DRY_RUN: echo $SHUTDOWN_CMD"
      echo "$SHUTDOWN_CMD" | tee -a "$WD_LOG"
      heartbeat shutdown_dry_run "$jst" "$DEADLINE" "$hage" ""
      exit 0
    fi
    log "executing: $SHUTDOWN_CMD"
    heartbeat shutdown_issued "$jst" "$DEADLINE" "$hage" ""
    # shellcheck disable=SC2086
    $SHUTDOWN_CMD >> "$WD_LOG" 2>&1
    rc=$?
    log "shutdown command returned rc=$rc (still alive); retrying in ${POLL}s"
    # Do not spin: keep trying every poll interval.
  fi
  sleep "$POLL"
done
