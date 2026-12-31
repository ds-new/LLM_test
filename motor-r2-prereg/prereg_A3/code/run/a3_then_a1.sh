#!/bin/bash
# Placed at r2-v64/pp/v64_chain.sh, the path that the queue of A2 starts when it has done what it can for its two main models; the script that was there is kept as v64_chain_a1.sh.
#   1  Addendum A3, the arm that pays both answers: five runs of Qwen3-4B, five of GLM-4-9B, then its analysis. Only when both main models of A2 are over, so that A3 never overtakes A2
#   2  A1-b and A1-c exactly as before
#   3  A3 once more when something of it is missing
#   4  still something missing: a second process of this script ("later") waits for the end of the queue, tries again, and then waits for a3/RETRY_A3 (made after a repair) until the
#      deadline of A3. While it waits it holds no lock, so the queue of A2 can be started again. At the deadline the runs that exist are analysed
# A3 needs a3/exp/SIGNED, a3/exp/A3.json and a3/code. A signature that is newer than a result of A2 does not count. While a3/HOLD_A3 exists no part of A3 starts. Everything is resumable, and
# only one process works on A3 at a time. The name of this file keeps "v64_", so the idle watchdog sees a job.
set -uo pipefail
A=${A2_ROOT:-/root/autodl-tmp}; W=$A/a3; E=$W/exp; X=$A/a2/exp; P=$A/r2-v64/pp; mkdir -p $E; LOG=$E/queue3.log; PY=${A2_PY:-/root/r2-venv/bin/python}; TICK=${A3_TICK:-60}
END=${A3_END:-$(TZ=Asia/Shanghai date -d '2027-01-09 12:00' +%s)}; ME=$(readlink -f "$0")
note() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
path() { case $1 in 4b) echo $A/models/Qwen3-4B-Instruct-2507;; g9b) echo $A/models/GLM-4-9B-0414;; esac; }
late() { local f; for f in $X/a2_combined.json $X/4b/a2_results.json $X/g9b/a2_results.json; do [ -f $f ] && [ $E/SIGNED -nt $f ] && return 0; done; return 1; }
valid() { [ -f $E/SIGNED ] && [ -f $E/A3.json ] && [ -f $W/code/a3run/chain3.py ] && ! late; }
usable() { [ -f $X/$1/DONE_runs ] && [ -f $X/$1/registration.json ]; }          # a model that a rule of A2 stopped, that ran out of budget or was given up gets no third arm
over() { [ -f $X/$1/DONE_runs ] || [ -f $X/$1/RULE_STOP ] || [ -f $X/$1/TIME_STOP ] || [ -f $X/$1/UNFINISHED ]; }
suite_over() { over 4b && over g9b; }
final() { ! usable $1 || [ -f $E/$1/DONE_runs ] || [ -f $E/$1/TIME_STOP ]; }          # nothing more can come for this model
go() { (cd $W/code && PATH=/root/r2-venv/bin:$PATH PYTHONPATH=$A/a2/code:$W/code timeout -k 60 $1 $PY -m a3run.chain3 "${@:2}" --exp $E --suite $X) >> $E/$2.out 2>&1 < /dev/null 8>&- 9>&-; }
analysis() { [ -f $E/a3_results.json ] && return 0; local n=$(ls $E/*/DONE_both-* 2>/dev/null | wc -l); [ $n -gt 0 ] || return 0; go 3h analysis; note "A3 analysis of $n runs rc=$?"; }
a3() {
  if [ -f $E/SIGNED ] && late; then note "A3 was signed after a result of A2 had been written: not run"; return 0; fi
  valid || { note "A3 is not signed or not installed: skipped"; return 0; }
  [ -e $W/HOLD_A3 ] && { note "HOLD_A3: skipped"; return 0; }
  suite_over || { note "a main model of A2 is not over: A3 waits"; return 0; }
  for m in 4b g9b; do
    usable $m || { note "$m has no complete runs in A2: no third arm"; continue; }
    final $m && continue
    note "A3 predict $m"; go 3h predict --model $m --path $(path $m); note "A3 predict $m rc=$?"
    note "A3 runs $m start"; go 100h runs --model $m --path $(path $m); note "A3 runs $m rc=$?"
  done
  final 4b && final g9b && analysis
}
open() { valid && [ ! -f $E/a3_results.json ] && { ! suite_over || usable 4b || usable g9b; }; }          # A3 has something left to do
later() {
  exec 9> $X/queue.lock; exec 8> $E/queue3.lock; flock 9; flock 8; note "later: the queue has ended (pid $$)"
  while open; do
    a3; open || break
    note "A3 is not complete: waiting for $W/RETRY_A3 until $(date -d @$END '+%F %T')"; flock -u 8; flock -u 9
    while [ ! -e $W/RETRY_A3 ]; do
      [ -f $E/a3_results.json ] && break 2          # a queue that was started again has done it
      [ $(date +%s) -ge $END ] && { flock 8; open && analysis; note "later: deadline"; return; }
      sleep $TICK
    done
    rm -f $W/RETRY_A3; note "RETRY_A3 seen"; flock 9; flock 8
  done
  note "later: end"
}
[ "${1:-}" = later ] && { later; exit 0; }
exec 8> $E/queue3.lock; flock -n 8 || { note "another process works on A3: this one ends (pid $$)"; exit 0; }
note "a3_then_a1 start (pid $$)"
[ -f $E/A3.json ] && ! grep -q "$(sha256sum < "$ME" | cut -c1-64)" $E/A3.json && note "THIS START SCRIPT DIFFERS FROM THE REGISTERED ONE"
a3
# A1 leaves an exporter in the background that lives as long as any process is called v64_chain.sh: it must inherit neither lock
if [ -f $P/v64_chain_a1.sh ]; then note "A1 chain (A1-b, A1-c)"; bash $P/v64_chain_a1.sh 8>&- 9>&-; rc=$?; note "A1 chain rc=$rc"; else rc=1; note "the script of A1 is missing"; fi
open && a3
if open; then (setsid bash "$ME" later 8>&- 9>&- < /dev/null >> $E/later.out 2>&1 &); note "A3 is not complete: a second process goes on when the queue has ended"; fi
note "a3_then_a1 end"; exit $rc
