#!/bin/bash
# sft2_build.sh -- CPU only: harvest -> replay through the environment -> task-balanced demonstration file -> token file.
# Reads training traces and train variations only; writes new files under data/sw (nothing is overwritten or deleted).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; D=$R2/data/sw; SW_DIR=$R2/swrl; DRY=0; LOG=$R2/logs/sft2_build.log
exec > >(tee -a $LOG) 2>&1
echo "== $(date '+%F %T') sft2_build start"
for f in $D/sw_harvest_rows.jsonl $D/sw_demos_h.jsonl $D/sw_demos_v2.jsonl $D/sw_sft2_tok.jsonl; do [ -e $f ] && { echo "exists: $f"; exit 2; }; done
md5sum $D/sw_demos.jsonl $D/sw_train.jsonl $D/sw_train_bal.jsonl $D/sw_dev.jsonl $D/sw_sft_tok.jsonl
python3 $R2/scripts/sw_harvest.py --r2 $R2 --runs sw_rl3_A_s1,sw_rl3_B_s1,sw_rl2_T_s1 --demos $D/sw_demos.jsonl --out $D/sw_harvest_rows.jsonl --k 3 --full 60 || { echo "harvest failed"; exit 3; }
export JAVA_TOOL_OPTIONS="-Xmx160m -XX:+UseSerialGC" SW_PORT=8791
source $SW_DIR/sw_pool.sh
trap 'sw_pool_stop' EXIT
sw_pool_start 24 $R2/logs/sft2_build_pool.log || exit 4
( source $R2/sw_env/bin/activate; python $SW_DIR/sw_demos.py --url $SW_URL --data $D/sw_harvest_rows.jsonl --out $D/sw_demos_h.jsonl --drop-invalid --threads 24 ) || { echo "replay failed"; exit 5; }
echo "pool memory: $(sw_pool_mem)"
sw_pool_stop
python3 $R2/scripts/sw_demos_mix.py --gold $D/sw_demos.jsonl --harvest $D/sw_demos_h.jsonl --out $D/sw_demos_v2.jsonl --per-task 60 || { echo "mix failed"; exit 6; }
( source /root/arl_env/activate.sh > /dev/null 2>&1; python3 $SW_DIR/sw_sft.py --demos $D/sw_demos_v2.jsonl --model $ARL/models/Qwen3-4B-Instruct-2507 --out $D/sw_sft2_tok.jsonl ) || { echo "tokenize failed"; exit 7; }
wc -l $D/sw_harvest_rows.jsonl $D/sw_demos_h.jsonl $D/sw_demos_v2.jsonl $D/sw_sft2_tok.jsonl
md5sum $D/sw_demos_v2.jsonl $D/sw_sft2_tok.jsonl $D/sw_demos.jsonl $D/sw_sft_tok.jsonl
echo "== $(date '+%F %T') SFT2DATA_OK"
