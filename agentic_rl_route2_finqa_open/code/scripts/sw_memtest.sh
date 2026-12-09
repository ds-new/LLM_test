#!/bin/bash
# sw_memtest.sh "JAVA OPTS" ROUNDS PORT -- start a 144-worker pool with the given JVM options, replay the dev gold paths
set -u
R2=/root/autodl-tmp/arl/r2; SW_DIR=$R2/swrl; DRY=0
OPTS=$1; ROUNDS=$2; export SW_PORT=$3
[ -n "$OPTS" ] && export JAVA_TOOL_OPTIONS="$OPTS"
source $SW_DIR/sw_pool.sh
echo "[$(date '+%F %T')] memtest opts=[$OPTS] rounds=$ROUNDS port=$SW_PORT"
sw_pool_start 144 $R2/logs/sw_memtest_pool_$SW_PORT.log || exit 3
p=$(pgrep -g "$SW_POOL_PID" java | head -1)
echo "java processes: $(pgrep -g "$SW_POOL_PID" java | wc -l); env of one: $(tr '\0' '\n' < /proc/$p/environ | grep JAVA_TOOL || echo none); args: $(ps -o args= -p $p | cut -c1-160)"
python3 $R2/scripts/sw_memtest.py "$SW_URL" ${SW_MEMTEST_FILE:-$R2/data/sw/sw_dev.jsonl} "$ROUNDS" "$SW_POOL_PID"
echo "[$(date '+%F %T')] memtest end rc=$? pool memory $(sw_pool_mem); cgroup $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
sw_pool_stop
