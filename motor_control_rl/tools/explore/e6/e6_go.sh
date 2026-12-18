#!/bin/bash
# Chain after the v3 gate: if (and only if) the gate passed, re-arm the shutdown watcher and run E6 (v3-start C-hi rehearsal,
# 50 steps, lr 3e-5) and its readouts. Abort before the start: touch /root/autodl-tmp/r2-sft3/e6/state/GO_CANCEL
A=/root/autodl-tmp; HC=$A/r2-hostcheck; V=$A/r2-sft3/v3; X=$A/r2-sft3/e6; mkdir -p $X/state
L=$X/state/go.log; note() { echo "$(date '+%F %T') $*" >> $L; }
note "waiting for the v3 gate (pid $$)"
for i in $(seq 1080); do [ -e $V/state/V3_DONE ] && break; [ -e $X/state/GO_CANCEL ] && { note "cancelled"; exit 0; }; sleep 20; done
[ -e $V/state/V3_DONE ] || { note "V3_DONE never appeared"; exit 1; }
[ -e $X/state/GO_CANCEL ] && { note "cancelled"; exit 0; }
rc=$(cat $V/state/ACCEPT.rc 2>/dev/null)
[ "$rc" = "0" ] || { note "gate rc='$rc' (not passed): E6 is not started"; exit 0; }
grep -q '^ACCEPTANCE: PASS' $V/ACCEPT.txt || { note "ACCEPT.txt does not say PASS: E6 is not started"; exit 0; }
old=$(sed -n '1s/^pid \([0-9]*\) .*/\1/p' $HC/cap.armed); touch $HC/cap.cancel
for i in $(seq 30); do kill -0 "$old" 2>/dev/null || break; sleep 5; done
if kill -0 "$old" 2>/dev/null && grep -q cap_watch /proc/$old/cmdline 2>/dev/null; then kill "$old"; sleep 1; note "old watcher $old had to be stopped by signal"; fi
nohup setsid bash $HC/cap_watch2.sh ${E6_DEADLINE_S:-16200} 25 > /dev/null 2>&1 &
sleep 3; note "watcher re-armed: $(head -n 1 $HC/cap.armed)"
nohup setsid bash $X/e6_post.sh > $X/post.nohup 2>&1 &
bash $X/e6_rl.sh > $X/nohup.log 2>&1; note "e6_rl rc=$?"
for i in $(seq 240); do [ -e $X/state/POST_DONE ] && break; sleep 15; done
note "post: $(tail -n 1 $X/post/post.log 2>/dev/null)"
