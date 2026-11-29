#!/bin/bash
# lib_arl.sh -- shared helpers for the ARL machine-side scripts.
# Sourced by run_job.sh, stop_job.sh, watchdog.sh, job_status.sh, retool_smoke.sh.
# Never kills anything that is not tagged as ours (process group of a job we
# started, or a process whose environment carries our tag).

ARL_ROOT="${ARL_ROOT:-/root/autodl-tmp/arl}"
ARL_STATE="${ARL_STATE:-$ARL_ROOT/state}"
ARL_JOBS_DIR="${ARL_JOBS_DIR:-$ARL_STATE/jobs}"
ARL_HOLD_FILE="${ARL_HOLD_FILE:-$ARL_ROOT/HOLD}"

arl_now() { date +%s; }
arl_iso() { date -u -d "@${1:-$(date +%s)}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u +%Y-%m-%dT%H:%M:%SZ; }
arl_log() { printf '[%s] %s\n' "$(arl_iso)" "$*"; }

# JSON string escaper (no jq dependency).
arl_json_str() {
  local s=${1-}
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\n'/\\n}
  s=${s//$'\r'/\\r}
  s=${s//$'\t'/\\t}
  printf '"%s"' "$s"
}

# Write a file atomically (content from stdin).
arl_atomic_write() {
  local dst=$1 tmp
  tmp="$(dirname "$dst")/.$(basename "$dst").tmp.$$"
  cat > "$tmp" && mv -f "$tmp" "$dst"
}

# Field of /proc/<pid>/stat after the "(comm)" part: 1=state 2=ppid 3=pgrp.
# (comm may contain spaces, so strip through the last ')'.)
arl_stat_field() {
  local line n=$2
  local -a f
  { read -r line < "/proc/$1/stat"; } 2>/dev/null || return 1
  line=${line##*) }
  read -r -a f <<< "$line"
  echo "${f[$((n - 1))]}"
}

arl_pid_alive() {
  local pid=${1:-}
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  [ -d "/proc/$pid" ] || return 1
  # zombie counts as dead
  local st
  st=$(arl_stat_field "$pid" 1) || return 1
  [ "$st" != "Z" ]
}

# Does /proc/<pid>/environ contain exactly KEY=VALUE ?
arl_proc_has_env() {
  local pid=$1 kv=$2
  [ -r "/proc/$pid/environ" ] || return 1
  { tr '\0' '\n' < "/proc/$pid/environ"; } 2>/dev/null | grep -qxF -- "$kv"
}

arl_proc_cmdline() { { tr '\0' ' ' < "/proc/$1/cmdline"; } 2>/dev/null; }

# Ancestors of the current shell (never kill those).
arl_ancestors() {
  local p=$$
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    echo "$p"
    p=$(arl_stat_field "$p" 2)
  done
}

# Safety filter: refuse to touch pid 1, our ancestors, or anything that looks
# like JupyterLab / the AutoDL agent, even if it somehow carries our tag.
arl_is_protected_pid() {
  local pid=$1
  [ "$pid" -le 1 ] 2>/dev/null && return 0
  local a
  for a in $ARL_PROTECTED_PIDS; do [ "$a" = "$pid" ] && return 0; done
  local cmd head
  cmd=$(arl_proc_cmdline "$pid")
  case "$cmd" in
    *jupyter*|*sshd*) return 0 ;;
  esac
  # AutoDL services: look at the program name only (argv[0..1]); matching the whole
  # command line protected ray's gcs_server ("--log_dir=/root/autodl-tmp/... --metrics-agent-port")
  # so it survived stop_ray (train NOTES 14:06).
  head=$(printf '%s' "$cmd" | awk '{print $1, $2}')
  case "$head" in
    *autopanel*|*autodl*agent*) return 0 ;;
  esac
  return 1
}

# List pids that belong to us: members of process group $1 (may be empty)
# plus processes whose environ contains $2 (KEY=VALUE, may be empty).
arl_collect_pids() {
  local pgid=${1:-} envkv=${2:-} pid pg ppid me=$BASHPID
  ARL_PROTECTED_PIDS="$(arl_ancestors | tr '\n' ' ') $me"
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    # skip this collector and its own short-lived helpers (tr/awk/grep)
    ppid=$(arl_stat_field "$pid" 2)
    [ "$ppid" = "$me" ] && continue
    arl_is_protected_pid "$pid" && continue
    if [ -n "$pgid" ]; then
      pg=$(arl_stat_field "$pid" 3)
      if [ "$pg" = "$pgid" ]; then echo "$pid"; continue; fi
    fi
    if [ -n "$envkv" ] && arl_proc_has_env "$pid" "$envkv"; then echo "$pid"; fi
  done
}

# Terminate our processes: SIGTERM, wait up to $3 seconds, then SIGKILL the
# remaining ones of the *same* set. Prints a summary.
arl_terminate_tagged() {
  local pgid=${1:-} envkv=${2:-} grace=${3:-30} pids left p i
  pids=$(arl_collect_pids "$pgid" "$envkv" | sort -n | uniq)
  if [ -z "$pids" ]; then arl_log "no tagged processes (pgid=$pgid env=$envkv)"; return 0; fi
  arl_log "SIGTERM -> $(echo $pids | wc -w) processes (pgid=$pgid env=$envkv): $(echo $pids)"
  for p in $pids; do kill -TERM "$p" 2>/dev/null || true; done
  for ((i = 0; i < grace; i++)); do
    left=""
    for p in $pids; do arl_pid_alive "$p" && left="$left $p"; done
    [ -z "$left" ] && break
    sleep 1
  done
  if [ -n "$left" ]; then
    arl_log "SIGKILL (still alive after ${grace}s, same tagged set only):$left"
    for p in $left; do kill -KILL "$p" 2>/dev/null || true; done
    sleep 1
  fi
  # Late children that appeared during the grace period.
  local late
  late=$(arl_collect_pids "$pgid" "$envkv")
  if [ -n "$late" ]; then
    arl_log "late tagged processes, SIGKILL: $(echo $late)"
    for p in $late; do kill -KILL "$p" 2>/dev/null || true; done
  fi
  return 0
}

# ---------------------------------------------------------------- job state
arl_job_dir() { echo "$ARL_JOBS_DIR/$1"; }

# arl_write_job_state <job_dir> <status> [exit_code] [reason]
arl_write_job_state() {
  local dir=$1 status=$2 rc=${3:-} reason=${4:-}
  local now pid pgid start end name
  now=$(arl_now)
  pid=$(cat "$dir/pid" 2>/dev/null || true)
  pgid=$(cat "$dir/pgid" 2>/dev/null || true)
  start=$(cat "$dir/start_ts" 2>/dev/null || true)
  name=$(basename "$dir")
  end=""
  case "$status" in
    succeeded|failed|stopped|lost) end=$now; [ -f "$dir/end_ts" ] || echo "$now" > "$dir/end_ts"; end=$(cat "$dir/end_ts") ;;
  esac
  echo "$status" | arl_atomic_write "$dir/status"
  [ -n "$rc" ] && echo "$rc" | arl_atomic_write "$dir/exit_code"
  {
    printf '{'
    printf '"job_id":%s,' "$(arl_json_str "$name")"
    printf '"status":%s,' "$(arl_json_str "$status")"
    printf '"exit_code":%s,' "${rc:-null}"
    printf '"reason":%s,' "$(arl_json_str "$reason")"
    printf '"pid":%s,' "${pid:-null}"
    printf '"pgid":%s,' "${pgid:-null}"
    printf '"start_ts":%s,' "${start:-null}"
    printf '"start":%s,' "$(arl_json_str "$( [ -n "$start" ] && arl_iso "$start")")"
    printf '"end_ts":%s,' "${end:-null}"
    printf '"end":%s,' "$(arl_json_str "$( [ -n "$end" ] && arl_iso "$end")")"
    printf '"updated":%s,' "$(arl_json_str "$(arl_iso "$now")")"
    printf '"cmd":%s,' "$(arl_json_str "$(cat "$dir/cmd.txt" 2>/dev/null)")"
    printf '"log":%s' "$(arl_json_str "$dir/output.log")"
    printf '}\n'
  } | arl_atomic_write "$dir/state.json"
}

# Effective status: "running" with a dead wrapper becomes "lost".
arl_job_effective_status() {
  local dir=$1 st pid
  st=$(cat "$dir/status" 2>/dev/null || echo missing)
  if [ "$st" = "running" ] || [ "$st" = "stopping" ] || [ "$st" = "starting" ]; then
    pid=$(cat "$dir/pid" 2>/dev/null || true)
    if [ -n "$pid" ] && ! arl_pid_alive "$pid"; then
      echo lost; return
    fi
    if [ -z "$pid" ] && [ "$st" = "starting" ]; then
      # Wrapper never wrote its pid: lost after 120 s.
      local c
      c=$(stat -c %Y "$dir/status" 2>/dev/null || echo 0)
      if [ $(( $(arl_now) - c )) -gt 120 ]; then echo lost; return; fi
    fi
  fi
  echo "$st"
}

arl_any_job_running() {
  # Prints job ids of our jobs that are still running (excluding $1).
  local skip=${1:-} d st
  [ -d "$ARL_JOBS_DIR" ] || return 0
  for d in "$ARL_JOBS_DIR"/*/; do
    [ -d "$d" ] || continue
    d=${d%/}
    [ -L "$d" ] && continue
    [ "$(basename "$d")" = "$skip" ] && continue
    st=$(arl_job_effective_status "$d")
    case "$st" in running|starting|stopping) basename "$d" ;; esac
  done
}
