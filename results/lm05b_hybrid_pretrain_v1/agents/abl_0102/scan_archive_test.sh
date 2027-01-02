#!/usr/bin/env bash
# Container-only test of scan_archive_0102.sh on fake archives (PACK_ROOT points it at a temp tree); fake tokens are
# built at run time, so this file holds none.
set -u
T=$(mktemp -d /tmp/fakescan.XXXXXX); S=$(cd "$(dirname "$0")" && pwd)
TOK_HF="hf_$(printf 'A%.0s' $(seq 34))"; TOK_JS="\"_xsrf\": \"2|$(printf 'c%.0s' $(seq 20))|1700000000\""
mkdir -p $T/records_0101 $T/wandb_offline $T/elsewhere $T/b/wandb/offline-run-1/files $T/c/lm05b_agents $T/c/wandb_offline $T/d/eval
echo '{"host": "x"}' > $T/b/wandb/offline-run-1/files/wandb-metadata.json
printf 'bin\000%s\001' "$TOK_HF" > $T/b/wandb/offline-run-1/run-1.wandb
tar czf $T/c/wandb_offline/inner_wandb.tar.gz -C $T/b wandb
echo "a clean record; the pattern text _xsrf= alone" > $T/c/lm05b_agents/a.txt
tar czf $T/records_0101/with_inner.tar.gz -C $T/c lm05b_agents wandb_offline
echo "{$TOK_JS}" > $T/d/eval/samples_x.jsonl; echo ok > $T/d/eval/clean.json
tar czf $T/records_0101/samples.tar.gz -C $T/d eval
tar czf $T/wandb_offline/clean.tar.gz -C $T/c lm05b_agents
cp $T/wandb_offline/clean.tar.gz $T/elsewhere/
for a in records_0101/with_inner.tar.gz records_0101/samples.tar.gz wandb_offline/clean.tar.gz; do
  echo "== $a"; PACK_ROOT=$T bash $S/scan_archive_0102.sh $T/$a 2>&1 | sed "s|$T|<T>|g"; echo rc=${PIPESTATUS[0]}; echo "-- names:"; cat $T/$a.scan.txt
done
echo "== again (exists)"; PACK_ROOT=$T bash $S/scan_archive_0102.sh $T/wandb_offline/clean.tar.gz 2>&1 | sed "s|$T|<T>|g"; echo rc=${PIPESTATUS[0]}
echo "== outside the allowed folders"; PACK_ROOT=$T bash $S/scan_archive_0102.sh $T/elsewhere/clean.tar.gz 2>&1 | sed "s|$T|<T>|g"; echo rc=${PIPESTATUS[0]}
echo "== temp folders left: $(find $T -maxdepth 1 -name 'scan_archive_0102.*' | wc -l)"
rm -rf $T
