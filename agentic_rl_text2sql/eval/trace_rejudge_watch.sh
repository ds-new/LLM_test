#!/bin/bash
# trace_rejudge_watch.sh -- D13: after each group's training ends (final checkpoint iter_0000149 written,
# or the chain reports a failure), run trace_rejudge.sh on the whole group once. Polls every 5 min,
# CPU only, read-only on training artefacts; exits after A, B, C are done, on CHAIN_FAILED, when the chain
# job is no longer running (so it never keeps the machine watchdog from shutting down), or after 20 h.
set -u
A=/root/autodl-tmp/arl; K=$A/evalkit; ST=$A/state/eval/trace_rejudge; CS=$A/state/train/chain/chain_status.txt
CHAIN_JOB=${CHAIN_JOB:-$(readlink -f $A/state/jobs/latest-sqlrl_chain)}
mkdir -p $ST
t_end=$(( $(date +%s) + 72000 ))
for G in A B C; do
  while :; do
    it=$(cat $A/ckpt/sqlrl_${G}_s1234/dist/latest_checkpointed_iteration.txt 2>/dev/null)
    if [ "$it" = 149 ]; then sleep 120; break; fi
    if grep -q CHAIN_FAILED $CS 2>/dev/null; then echo "$(date -Is) chain failed; final pass on $G" >> $ST/watch.log; bash $K/trace_rejudge.sh $G >> $ST/watch.log 2>&1; exit 0; fi
    case "$(cat $CHAIN_JOB/status 2>/dev/null)" in running|starting|stopping) ;; *)
      echo "$(date -Is) chain job not running; final pass on $G" >> $ST/watch.log; bash $K/trace_rejudge.sh $G >> $ST/watch.log 2>&1; exit 0 ;;
    esac
    [ $(date +%s) -gt $t_end ] && { echo "$(date -Is) give up" >> $ST/watch.log; exit 0; }
    sleep 300
  done
  echo "$(date -Is) group $G finished -> rejudge" >> $ST/watch.log
  COMPLETE_ONLY=0 bash $K/trace_rejudge.sh $G >> $ST/watch.log 2>&1
  echo "$(date -Is) group $G rc=$?" >> $ST/watch.log
done
