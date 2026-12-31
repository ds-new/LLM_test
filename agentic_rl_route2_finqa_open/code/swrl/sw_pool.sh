# sourced by run_swrl.sh / run_swsft.sh / posteval_sw.sh: ScienceWorld environment pool in sw_env, stopped only by
# its own process group (setsid) -- never pkill.  Needs R2, SW_DIR, DRY; sets SW_URL.
SW_PORT=${SW_PORT:-8765}; SW_POOL_PID=""
SW_JAVA=${SW_JAVA:-$R2/sw_jdk}; SW_VENV=${SW_VENV:-$R2/sw_env}
export SW_URL=${SW_URL:-http://127.0.0.1:$SW_PORT}
sw_pool_start() {  # WORKERS LOG
  local n=$1 log=$2 t0
  if [ "$DRY" = 1 ]; then echo "[dry] (JAVA_HOME=$SW_JAVA; source $SW_VENV/bin/activate; setsid python $SW_DIR/sw_server.py --port $SW_PORT --workers $n --fast 1 > $log) &"; return 0; fi
  ( export JAVA_HOME=$SW_JAVA PATH=$SW_JAVA/bin:$PATH; source "$SW_VENV/bin/activate"
    exec setsid python "$SW_DIR/sw_server.py" --port "$SW_PORT" --workers "$n" --fast 1 ) > "$log" 2>&1 < /dev/null &
  SW_POOL_PID=$!
  t0=$(date +%s)
  until curl -s -m 3 "$SW_URL/health" > /dev/null 2>&1; do
    kill -0 "$SW_POOL_PID" 2>/dev/null || { echo "sw pool died (see $log)" >&2; SW_POOL_PID=""; return 1; }
    [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "sw pool not ready in 600s" >&2; return 1; }
    sleep 3
  done
  echo "sw pool ready: $n workers pid=$SW_POOL_PID $(( $(date +%s) - t0 ))s"
}
sw_pool_stop() {
  [ -n "$SW_POOL_PID" ] || return 0
  kill -TERM -- "-$SW_POOL_PID" 2>/dev/null || kill -TERM "$SW_POOL_PID" 2>/dev/null
  for _ in $(seq 20); do kill -0 "$SW_POOL_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$SW_POOL_PID" 2>/dev/null
  SW_POOL_PID=""
}
sw_pool_mem() { [ -n "$SW_POOL_PID" ] && ps -o rss= -g "$SW_POOL_PID" 2>/dev/null | awk '{s+=$1} END {printf "%.1f GB", s/1048576}'; }
