#!/bin/bash
# Cloud-side test of run_job.sh / stop_job.sh / watchdog.sh / job_status.sh
# with fake jobs. Never shuts anything down: DRY_RUN=1 and a fake shutdown cmd.
# Usage: bash tests/test_jobs.sh      (uses a throw-away ARL_ROOT under /tmp)
set -u
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ARL_ROOT="$(mktemp -d /tmp/arl_test.XXXXXX)"
export ARL_STATE="$ARL_ROOT/state" ARL_JOBS_DIR="$ARL_ROOT/state/jobs" ARL_HOLD_FILE="$ARL_ROOT/HOLD"
source "$HERE/lib_arl.sh"
PASS=0; FAIL=0
ok()   { echo "PASS: $*"; PASS=$((PASS+1)); }
bad()  { echo "FAIL: $*"; FAIL=$((FAIL+1)); }
check(){ local d=$1; shift; if "$@"; then ok "$d"; else bad "$d"; fi; }
wait_status() { # job want timeout
  local j=$1 want=$2 t=${3:-20} s
  for _ in $(seq 1 $((t*10))); do
    s=$(arl_job_effective_status "$ARL_JOBS_DIR/$j")
    [ "$s" = "$want" ] && return 0
    sleep 0.1
  done
  echo "  (status of $j is $s, wanted $want)"; return 1
}
wd() { # run watchdog in foreground with fast timings; prints its log tail
  DRY_RUN=1 timeout "${WD_TIMEOUT:-30}" bash "$HERE/watchdog.sh" --poll 1 --hold-ttl "${TTL:-100}" --grace "${GRACE:-3}" \
    --shutdown-cmd "fake_shutdown" "$@"
}
reset_wd() { rm -f "$ARL_STATE/watchdog.log" "$ARL_STATE/watchdog.json" "$ARL_HOLD_FILE"; }

echo "ARL_ROOT=$ARL_ROOT"

# 1. success -------------------------------------------------------------
J=$(bash "$HERE/run_job.sh" -n ok -- bash -c 'echo hello; sleep 2; exit 0')
check "success job is running" wait_status "$J" running 5
check "success job ends succeeded" wait_status "$J" succeeded 10
check "exit code 0 recorded" test "$(cat "$ARL_JOBS_DIR/$J/exit_code")" = 0
check "output captured" grep -q hello "$ARL_JOBS_DIR/$J/output.log"
check "state.json is valid JSON" python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$ARL_JOBS_DIR/$J/state.json"
reset_wd
t0=$(date +%s); OUT=$(wd --job "$J"); t1=$(date +%s)
check "watchdog fires after success (dry run)" grep -q "fake_shutdown" <<< "$OUT"
check "watchdog waited ~grace (>=3s)" test $((t1 - t0)) -ge 3
check "heartbeat says shutdown_dry_run" grep -q '"state":"shutdown_dry_run"' "$ARL_STATE/watchdog.json"

# 2. failure -------------------------------------------------------------
J2=$(bash "$HERE/run_job.sh" -n bad -- bash -c 'sleep 1; exit 3')
check "failed job ends failed" wait_status "$J2" failed 10
check "exit code 3 recorded" test "$(cat "$ARL_JOBS_DIR/$J2/exit_code")" = 3
reset_wd
OUT=$(wd --job "$J2")
check "watchdog fires after failure (dry run)" grep -q "fake_shutdown" <<< "$OUT"

# 3. HOLD blocks; removing HOLD lets it fire ------------------------------
reset_wd
touch "$ARL_HOLD_FILE"
( sleep 8; rm -f "$ARL_HOLD_FILE" ) &
t0=$(date +%s); OUT=$(WD_TIMEOUT=40 wd --job "$J2"); t1=$(date +%s)
check "HOLD kept machine up for >= ~8+3 s (poll granularity 1 s)" test $((t1 - t0)) -ge 10
check "watchdog log shows held state" grep -q "state=held" "$ARL_STATE/watchdog.log"
check "fires after HOLD removed" grep -q "fake_shutdown" <<< "$OUT"

# 3b. HOLD that never goes away: no shutdown within timeout ----------------
reset_wd
touch "$ARL_HOLD_FILE"
OUT=$(WD_TIMEOUT=8 wd --job "$J2"); rc=$?
check "fresh HOLD: no shutdown within 8 s" test -z "$(grep fake_shutdown <<< "$OUT")"
check "fresh HOLD: heartbeat state=held" grep -q '"state":"held"' "$ARL_STATE/watchdog.json"

# 3c. stale HOLD does not block ---------------------------------------------
reset_wd
touch -d '-300 seconds' "$ARL_HOLD_FILE"
OUT=$(TTL=100 wd --job "$J2")
check "stale HOLD (300s > ttl 100s) does not block" grep -q "fake_shutdown" <<< "$OUT"
rm -f "$ARL_HOLD_FILE"

# 4. another running job blocks shutdown -----------------------------------
reset_wd
J4=$(bash "$HERE/run_job.sh" -n long -- bash -c 'sleep 6')
OUT=$(WD_TIMEOUT=30 wd --job "$J2")
check "waited for the other job, then fired" grep -q "state=other_jobs_running" "$ARL_STATE/watchdog.log"
check "fired after other job ended" grep -q "fake_shutdown" <<< "$OUT"

# 5. stop_job kills group + env-tagged daemon, spares untagged process -----
sleep 300 & DECOY=$!                               # not ours: must survive
J5=$(bash "$HERE/run_job.sh" -n stopme -- bash -c '
  setsid bash -c "exec -a fake_raylet sleep 300" & # daemonized, keeps env tag
  sleep 300 & sleep 300 & wait')
wait_status "$J5" running 5 >/dev/null
sleep 1
N=$(arl_collect_pids "$(cat "$ARL_JOBS_DIR/$J5/pgid")" "ARL_JOB_ID=$J5" | wc -l)
check "found >=4 tagged processes (wrapper, bash, 2 sleeps, daemon)" test "$N" -ge 4
DRY_RUN=1 bash "$HERE/stop_job.sh" "$J5" | grep -q fake_raylet && ok "dry-run lists daemonized child" || bad "dry-run lists daemonized child"
bash "$HERE/stop_job.sh" "$J5" 5 > /dev/null
sleep 1
N=$(arl_collect_pids "" "ARL_JOB_ID=$J5" | wc -l)
check "no tagged process left after stop" test "$N" -eq 0
check "job status is stopped" wait_status "$J5" stopped 5
check "decoy (untagged) process survived" arl_pid_alive "$DECOY"
kill "$DECOY" 2>/dev/null

# 6. wrapper killed -9 -> lost; watchdog treats it as ended ------------------
J6=$(bash "$HERE/run_job.sh" -n lostjob -- sleep 300)
wait_status "$J6" running 5 >/dev/null
kill -9 "$(cat "$ARL_JOBS_DIR/$J6/pid")"
check "status becomes lost" wait_status "$J6" lost 5
bash "$HERE/job_status.sh" "$J6" | grep -q '"status":"lost"' && ok "job_status.sh records lost" || bad "job_status.sh records lost"
bash "$HERE/stop_job.sh" "$J6" 2 > /dev/null   # orphaned sleep still tagged -> cleaned
reset_wd
OUT=$(wd --job "$J6")
check "watchdog fires after lost job" grep -q "fake_shutdown" <<< "$OUT"

# 7. idle mode + disarm ------------------------------------------------------
reset_wd
OUT=$(GRACE=2 wd --idle)
check "idle mode fires after grace" grep -q "fake_shutdown" <<< "$OUT"
reset_wd
( sleep 2; touch "$ARL_STATE/watchdog.disarm" ) &
OUT=$(GRACE=20 WD_TIMEOUT=15 wd --idle)
check "disarm exits without shutdown" test -z "$(grep fake_shutdown <<< "$OUT")"
check "heartbeat disarmed" grep -q '"state":"disarmed"' "$ARL_STATE/watchdog.json"

# 8. guard rails ---------------------------------------------------------------
bash "$HERE/watchdog.sh" --idle 2>/dev/null; check "watchdog refuses without explicit DRY_RUN" test $? -eq 2
( DRY_RUN=1 bash "$HERE/watchdog.sh" --idle --grace 100 --poll 1 & sleep 1; DRY_RUN=1 bash "$HERE/watchdog.sh" --idle 2>/dev/null; echo $? > "$ARL_ROOT/second_rc"; touch "$ARL_STATE/watchdog.disarm"; wait )
check "second watchdog refused (lock)" test "$(cat "$ARL_ROOT/second_rc")" = 3

bash "$HERE/job_status.sh"
echo "== $PASS passed, $FAIL failed  (ARL_ROOT=$ARL_ROOT)"
[ "$FAIL" = 0 ]
