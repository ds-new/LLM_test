#!/bin/bash
# download candidate datasets from ModelScope into r2/data/raw (light, sequential)
R=/root/autodl-tmp/arl/r2/data/raw
MS=/root/miniconda3/bin/modelscope
dl() { echo "[$(date +%T)] start $1 -> $2"; nice -n 19 $MS download --dataset "$1" --local_dir "$R/$2" "${@:3}" > "$R/../dl_$2.log" 2>&1; echo "[$(date +%T)] done $1 rc=$?"; du -sh "$R/$2"; }
dl OmniData/FinQA finqa_omnidata
dl evalscope/TAT-QA tatqa_evalscope
dl rootsautomation/MultiHiertt multihiertt_roots
dl OmniData/TAT-QA tatqa_omnidata
echo ALLDONE
