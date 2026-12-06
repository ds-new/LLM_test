#!/bin/bash
source /root/arl_env/activate.sh >/dev/null 2>&1
cd /root/autodl-tmp/arl/r2 && mkdir -p data/general && cd data/general
for id in modelscope/gsm8k AI-ModelScope/gsm8k cais/mmlu AI-ModelScope/mmlu modelscope/mmlu; do
  d=$(echo $id | tr '/' '__')
  echo "== $id"
  timeout 600 modelscope download --dataset $id --local_dir dl_$d > dl_$d.log 2>&1; echo "rc=$? $(du -sh dl_$d 2>/dev/null | cut -f1)"
done
echo PROBE_DONE
