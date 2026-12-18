#!/bin/bash
# Safety net: shut the machine down when (a) the hard deadline passes, or (b) none of our jobs has been running for IDLE_MIN
# consecutive minutes. Pause: touch /root/autodl-tmp/HOLD_SHUTDOWN ; stop this watcher: touch r2-hostcheck/cap.cancel
DEADLINE_S=${1:-18000}; IDLE_MIN=${2:-25}; F=/root/autodl-tmp/r2-hostcheck/cap
rm -f $F.cancel; end=$(( $(date +%s) + DEADLINE_S )); idle=0
echo "pid $$ armed $(date '+%F %T'); hard deadline $(date -d "+$DEADLINE_S seconds" '+%F %T'); idle limit $IDLE_MIN min" > $F.armed
PAT='run_explore.sh|e5b_rl.sh|e5b_post.sh|sft_train.py|sft_merge.py|sft_probe.py|rl.autodl|vllm|raylet|run_condition.sh|build_sft_data'
while :; do
  sleep 60
  [ -e $F.cancel ] && { echo "cancelled $(date '+%F %T')" >> $F.armed; exit 0; }
  [ -e /root/autodl-tmp/HOLD_SHUTDOWN ] && { idle=0; continue; }
  if [ $(date +%s) -ge $end ]; then echo "hard deadline reached $(date '+%F %T')" >> $F.armed; break; fi
  if pgrep -f "$PAT" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  echo "$(date '+%T') idle=$idle" > $F.state
  if [ $idle -ge $IDLE_MIN ]; then echo "no job for $idle min $(date '+%F %T')" >> $F.armed; break; fi
done
echo "shutting down $(date '+%F %T')" >> $F.armed; sync; sleep 2; /bin/sh /usr/bin/shutdown
