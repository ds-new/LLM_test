#!/bin/bash
# Chain: wait for the E5b post-processing to finish, re-arm the shutdown watcher with a later hard deadline, run SFT v3 up to its gate.
# Abort before the start: touch /root/autodl-tmp/r2-sft3/v3/state/GO_CANCEL
A=/root/autodl-tmp; HC=$A/r2-hostcheck; X=$A/r2-sft3/e5b; V=$A/r2-sft3/v3; mkdir -p $V/state
L=$V/state/go.log; note() { echo "$(date '+%F %T') $*" >> $L; }
note "waiting for the E5b post-processing (pid $$)"
for i in $(seq 900); do [ -e $X/state/POST_DONE ] && break; [ -e $V/state/GO_CANCEL ] && { note "cancelled"; exit 0; }; sleep 20; done
[ -e $X/state/POST_DONE ] || { note "POST_DONE never appeared"; exit 1; }
[ -e $V/state/GO_CANCEL ] && { note "cancelled"; exit 0; }
old=$(sed -n '1s/^pid \([0-9]*\) .*/\1/p' $HC/cap.armed); touch $HC/cap.cancel
for i in $(seq 30); do kill -0 "$old" 2>/dev/null || break; sleep 5; done
if kill -0 "$old" 2>/dev/null && grep -q cap_watch /proc/$old/cmdline 2>/dev/null; then kill "$old"; sleep 1; note "old watcher $old had to be stopped by signal"; fi
nohup setsid bash $HC/cap_watch2.sh ${V3_DEADLINE_S:-12600} 25 > /dev/null 2>&1 &
sleep 3; note "watcher re-armed: $(head -n 1 $HC/cap.armed)"
bash $A/r2-sft3/v3_run.sh >> $V/state/run.out 2>&1; note "v3_run rc=$?"
