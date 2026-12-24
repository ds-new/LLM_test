#!/bin/bash
# Queue after the 4B motor analysis (2026-12-23; order approved by the user the same day). Installed at r2-v63/pp/v64_chain.sh, the path that
# v63_analysis_watch.sh starts; the program name keeps "v64_", so the idle watchdog sees a job for as long as the queue runs.
#   1  A2, the two main models: preparation of both (smoke test, starting-model answers, decision rules, pilots with the complete check, frozen
#      predictions), then the registered runs of Qwen3-4B, then those of the second model; when both are over, the analysis of each and the tests over
#      both. Needs a2/exp/SIGNED, a2/exp/A2.json and a2/code. The third model, if there is one, takes the place of the second only when a registered rule stopped that one;
#      rule R0 is applied here: no frozen predictions although Qwen3-4B is over and the preparation has been tried once more
#   2  A1-b and A1-c exactly as before (r2-v64/pp/v64_chain.sh)
#   3  A2, the third model, if there is one: only when the clock allows it (apx/settings.py THIRD_DEADLINE; apx/chain.py decides)
# A1-a (the 8B motor runs) is not run: decision of the user, 2026-12-23, recorded in Addendum A2.
# Nothing here needs a person. When item 1 ends early for a reason that is neither a rule nor the budget (a program error), the queue waits up to 8 hours for
# a2/RETRY_A2 (made after a repair), then goes on with item 2 and tries item 1 again afterwards; what is still not finished then is given up (UNFINISHED) and
# the other main model is analysed alone. When the A1 script has waited two hours for a decision it is told to stop, and it is started again later. While
# a2/HOLD_A2 exists no further stage of items 1 and 3 starts (a stage is one preparation or the ten runs of one model; the running one is finished). Every use
# of HOLD_A2 and RETRY_A2 is written to the log and reported. Only one queue runs at a time.
set -uo pipefail
A=${A2_ROOT:-/root/autodl-tmp}; W=$A/a2; E=$W/exp; P=$A/r2-v64/pp; R=$A/r2-v65/a1a/A1A_READY; mkdir -p $E; LOG=$E/queue.log
PY=${A2_PY:-/root/r2-venv/bin/python}; TICK=${A2_TICK:-60}; PATIENCE=${A2_PATIENCE:-7200}; REPAIR=${A2_REPAIR:-28800}
S2=${A2_SECOND:-g9b}; S3=${A2_THIRD-8b}          # the second main model, and the third model that may take its place (empty: there is none)
note() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
path() { case $1 in 4b) echo $A/models/Qwen3-4B-Instruct-2507;; o7b) echo $A/models/Olmo-3-7B-Instruct;; g9b) echo $A/models/GLM-4-9B-0414;; 8b) echo $A/models/Qwen3-8B-nothink;; esac; }
has() { [ -f $E/$1/$2 ]; }
exec 9> $E/queue.lock; flock -n 9 || { note "another queue is running: this one ends (pid $$)"; exit 0; }
ready() { [ ! -e $W/HOLD_A2 ] && [ -f $E/SIGNED ] && [ -f $E/A2.json ] && [ -f $W/code/apx/chain.py ]; }
over() { has $1 DONE_runs || has $1 RULE_STOP || has $1 TIME_STOP || has $1 UNFINISHED; }
second() { has $S2 RULE_STOP && [ -n "$S3" ] && echo $S3 || echo $S2; }
main_over() { over 4b && over $(second); }
a2() {   # $1 = prep | runs | analysis, $2 = model, $3 = time limit
  ready || { [ -e $W/HOLD_A2 ] && note "HOLD_A2: $1 $2 skipped" || note "A2 not signed or not installed: $1 $2 skipped"; return 0; }
  case $1 in
    prep) over $2 && return 0; has $2 DONE_predictions && return 0;;
    runs) over $2 && return 0; has $2 registration.json || { note "no frozen predictions for $2: runs skipped"; return 0; };;
    analysis) has $2 DONE_analysis && return 0; has $2 DONE_runs || return 0;;
  esac
  [ $1 = analysis ] || [ -f $(path $2)/config.json ] || { note "model $2 is not on the disk: $1 skipped"; return 0; }
  note "A2 $1 $2 start"
  (cd $W/code && PATH=/root/r2-venv/bin:$PATH PYTHONPATH=$W/code timeout -k 60 $3 $PY -m apx.chain $1 --model $2 --path $(path $2) --exp $E) >> $E/$1-$2.out 2>&1 < /dev/null
  note "A2 $1 $2 rc=$?"
}
combine() {   # $1 = result file, the rest: arguments of apx.analyze; written once, only from finished analyses
  local f=$E/$1; shift; ready && [ ! -f $f ] || return 0
  for m in "$@"; do case $m in --*) ;; *) has $m DONE_analysis || return 0;; esac; done
  (cd $W/code && PYTHONPATH=$W/code timeout 2h $PY -m apx.analyze --exp $E --combine "$@") >> $E/combine.out 2>&1 < /dev/null; note "tests over the models $*: rc=$?"
}
main() {
  a2 prep 4b 24h; a2 prep $S2 30h; [ "$(second)" = "$S3" ] && a2 prep $S3 30h
  a2 runs 4b 160h
  if ready && over 4b && ! over $S2 && ! has $S2 registration.json; then          # rule R0
    a2 prep $S2 30h
    over $S2 || has $S2 registration.json || { mkdir -p $E/$S2; echo "R0: no frozen predictions after Qwen3-4B was over and the preparation was tried once more" > $E/$S2/RULE_STOP; note "R0: ${S3:-no other model} takes the place of $S2"; }
    [ "$(second)" = "$S3" ] && a2 prep $S3 30h
  fi
  a2 runs $(second) 160h; analyse
}
give_up() { over $1 || { mkdir -p $E/$1; echo "given up after the last attempt of the queue" > $E/$1/UNFINISHED; note "$1 is not finished and is given up"; }; }
analyse() { main_over || return 0; for m in 4b $(second); do a2 analysis $m 3h; done; combine a2_combined.json 4b $(second); }
repair() {   # 0: a repair was announced; 1: nobody came
  local t=0; note "A2 is not finished and neither a rule nor the budget explains it: waiting up to $REPAIR s for $W/RETRY_A2"
  while [ $t -lt $REPAIR ]; do [ -e $W/RETRY_A2 ] && { rm -f $W/RETRY_A2; note "RETRY_A2 seen"; return 0; }; sleep $TICK; t=$((t+TICK)); done; note "no repair: the queue goes on"; return 1
}
a1() {   # A1-b and A1-c; returns 1 when the script had to be told to stop
  [ -f $R ] && { mv $R $R.cancelled; note "A1A_READY set aside: the 8B motor runs (A1-a) are cancelled"; }
  note "A1 chain (A1-b, A1-c) start"; bash $P/v64_chain.sh & local pid=$! f=$P/chain/chain.log told=0
  while kill -0 $pid 2>/dev/null; do
    sleep $TICK
    if [ $told = 0 ] && tail -n 1 $f 2>/dev/null | grep -q ' hold: ' && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge $PATIENCE ]; then told=1; touch $P/STOP; note "A1 has waited $PATIENCE s for a decision: told to stop, the queue goes on ($(tail -n 1 $f | cut -c1-200))"; fi
  done
  wait $pid; note "A1 chain rc=$?"; [ $told = 0 ] && return 0; rm -f $P/STOP; return 1
}
note "queue start (pid $$)"
[ -f $E/A2.json ] && ! grep -q "\"run/a2_queue.sh\": \"$(sha256sum < "$0" | cut -c1-64)\"" $E/A2.json && note "THIS QUEUE SCRIPT DIFFERS FROM THE REGISTERED ONE"
main
while ready && ! main_over && repair; do main; done
a1; first=$?
main_over || main
[ $first = 0 ] || a1
main_over || main
if ready; then
  over 4b || { give_up 4b; main; }; give_up $(second); analyse          # giving up the first model lets rule R0 act on the second one
  if [ -z "$S3" ]; then note "there is no third model"; elif [ $(second) = $S2 ]; then a2 prep $S3 30h; a2 runs $S3 160h; a2 analysis $S3 3h; combine a2_combined_with_third.json 4b $S2 --third $S3; else note "no third model: $S3 took the place of $S2"; fi
fi
note "queue end"
