#!/bin/bash
# arl_analysis machine side: extract (+ why + supplement) + bundle. CPU only (cores 22-25, nice), read-only on
# training/eval outputs, writes only /root/autodl-tmp/arl/analysis/out/. Runs in the background:
#   [SKIP_FINAL=1] bash /root/autodl-tmp/arl/analysis/machine/extract_all.sh [extract.py args, e.g. --B 10000]
#   SKIP_FINAL=1: training-side only (no eval/final statistics, no supplement) -- use while post-hoc eval is running.
#   poll: cat /root/autodl-tmp/arl/analysis/out/STATUS   (running | done <secs> | failed <rc>)
#   then pull out/bundle/INDEX.txt and out/bundle/c<i>.b64 to cloud work/analysis/incoming/ and run run_all.sh there.
D=/root/autodl-tmp/arl/analysis
mkdir -p "$D/out"
echo "running $(date -Is)" > "$D/out/STATUS"
if [ "$SKIP_FINAL" = 1 ]; then XF="--skip-final"; SUP="echo 'supplement skipped (SKIP_FINAL=1)'"; else XF=""; SUP="python3 $D/machine/supplement.py --out $D/out"; fi
export SKIP_FINAL BUNDLE_ONLY
setsid nohup bash -c "
  t0=\$(date +%s)
  T='taskset -c 22-25 nice -n 10'
  \$T python3 $D/machine/extract.py $XF $* > $D/out/extract.log 2>&1 && \
  { \$T python3 $D/machine/why.py $D/out >> $D/out/extract.log 2>&1 || echo 'why FAILED (main outputs unaffected)' >> $D/out/extract.log; } && \
  { \$T $SUP >> $D/out/extract.log 2>&1 || echo 'supplement FAILED (main outputs unaffected)' >> $D/out/extract.log; } && \
  { [ \"\$SKIP_FINAL\" = 1 ] || \$T python3 $D/machine/items.py --out $D/out >> $D/out/extract.log 2>&1 || echo 'items FAILED' >> $D/out/extract.log; } && \
  { for f in report.json report.md val_check.json val_check.md; do [ -f /root/autodl-tmp/arl/eval/final/report/\$f ] && cp /root/autodl-tmp/arl/eval/final/report/\$f $D/out/evalreport_\$f; done; true; } && \
  \$T python3 $D/machine/bundle.py $D/out >> $D/out/extract.log 2>&1
  rc=\$?
  if [ \$rc = 0 ]; then echo \"done \$(( \$(date +%s) - t0 ))s \$(date -Is)\" > $D/out/STATUS; else echo \"failed \$rc \$(date -Is)\" > $D/out/STATUS; fi
" > /dev/null 2>&1 < /dev/null &
echo "started pid $!; poll $D/out/STATUS"
