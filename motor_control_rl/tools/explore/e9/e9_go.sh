#!/bin/bash
# Chain after E6: when the E6 readouts are done, re-arm the shutdown watcher and run E9 (v3-start C-lo blind rehearsal).
# Abort before the start: touch /root/autodl-tmp/r2-sft3/e9/state/GO_CANCEL
A=/root/autodl-tmp; HC=$A/r2-hostcheck; E6=$A/r2-sft3/e6; X=$A/r2-sft3/e9; mkdir -p $X/state
L=$X/state/go.log; note() { echo "$(date '+%F %T') $*" >> $L; }
note "waiting for the E6 readouts (pid $$)"
for i in $(seq 1080); do [ -e $E6/state/POST_DONE ] && break; [ -e $X/state/GO_CANCEL ] && { note "cancelled"; exit 0; }; sleep 20; done
[ -e $E6/state/POST_DONE ] || { note "E6 POST_DONE never appeared"; exit 1; }
[ -e $X/state/GO_CANCEL ] && { note "cancelled"; exit 0; }
sleep 20
old=$(sed -n '1s/^pid \([0-9]*\) .*/\1/p' $HC/cap.armed); touch $HC/cap.cancel
for i in $(seq 30); do kill -0 "$old" 2>/dev/null || break; sleep 5; done
if kill -0 "$old" 2>/dev/null && grep -q cap_watch /proc/$old/cmdline 2>/dev/null; then kill "$old"; sleep 1; note "old watcher $old had to be stopped by signal"; fi
nohup setsid bash $HC/cap_watch2.sh ${E9_DEADLINE_S:-14400} 25 > /dev/null 2>&1 &
sleep 3; note "watcher re-armed: $(head -n 1 $HC/cap.armed)"
nohup setsid bash $X/e9_post.sh > $X/post.nohup 2>&1 &
bash $X/e9_rl.sh > $X/nohup.log 2>&1; note "e9_rl rc=$?"
for i in $(seq 120); do [ -e $X/state/POST_DONE ] && break; sleep 5; done
note "post: $(tail -n 1 $X/post/post.log 2>/dev/null)"
