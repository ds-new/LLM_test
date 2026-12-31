#!/bin/bash
# s4_after_5a2.sh -- start the round-4 chain (robust version) once the ScienceWorld smoke re-check has ended.
ST=/root/autodl-tmp/arl/r2/state/main_status.txt; n=0
while ! grep -qE '\] STAGE5A2 (DONE|STOP)' $ST; do sleep 20; n=$((n+1)); [ $n -gt 540 ] && break; done
sleep 15
exec bash /root/autodl-tmp/arl/r2/scripts/stage4b_chain.sh
