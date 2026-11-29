#!/bin/bash
# job_status.sh [JOB_ID|latest-NAME]   -- print state.json of one job (with the
#                                         effective status, e.g. "lost")
# job_status.sh                         -- one line per job
set -u
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF_DIR/lib_arl.sh"

if [ $# -ge 1 ]; then
  DIR=$(arl_job_dir "$1")
  [ -d "$DIR" ] || { echo "{\"job_id\":$(arl_json_str "$1"),\"status\":\"missing\"}"; exit 1; }
  DIR=$(cd "$DIR" && pwd -P)
  eff=$(arl_job_effective_status "$DIR")
  st=$(cat "$DIR/status" 2>/dev/null)
  if [ "$eff" = lost ] && [ "$st" != lost ]; then
    arl_write_job_state "$DIR" lost "$(cat "$DIR/exit_code" 2>/dev/null)" "wrapper process disappeared"
  fi
  cat "$DIR/state.json"
  exit 0
fi

[ -d "$ARL_JOBS_DIR" ] || exit 0
for d in "$ARL_JOBS_DIR"/*/; do
  d=${d%/}; [ -L "$d" ] && continue
  printf '%-48s %-10s rc=%s\n' "$(basename "$d")" "$(arl_job_effective_status "$d")" "$(cat "$d/exit_code" 2>/dev/null || echo -)"
done
