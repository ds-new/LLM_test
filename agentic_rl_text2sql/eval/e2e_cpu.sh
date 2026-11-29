#!/bin/bash
# arl_eval: CPU-only end-to-end check of the post-hoc evaluation pipeline (no GPU, no SGLang, no Ray).
# Uses tests/fake_sglang_server.py (real tokenizer, scripted "gold" policy) in place of SGLang.
# All results under state/eval/e2e/ ; status lines in state/eval/e2e/status. Runs on cores 26-31.
set -u
A=/root/autodl-tmp/arl; K=$A/evalkit; E=$A/state/eval/e2e
source /root/arl_env/activate.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 ALLOW_BUSY_GPU=1 SGL_PORT=30199
export SLIME_DIR=/root/arl_env/src/slime SQLRL_DIR=$A/sqlrl SPIDER_EXEC_DIR=$A/datakit SCRIPTS_DIR=$A/scripts/env
D=$A/data/spider_clean
FAKE="python $K/tests/fake_sglang_server.py --data $D/dev.jsonl,$D/val_nonempty.jsonl,$D/test.jsonl"
rm -rf "$E"; mkdir -p "$E"
st() { echo "$*" >> "$E/status"; }
st "start $(date -Is)"

# 1) unit tests on the machine (real torch/slime, machine datakit)
PYTHONPATH="$A/sqlrl_tools/pylib" python -m pytest -q -p no:cacheprovider $K/tests > $E/pytest.log 2>&1
st "pytest rc=$? $(tail -1 $E/pytest.log)"

# 2) gold policy, HF model, val+dev+test, full sets -> every metric must be exactly 1.0
t=$(date +%s)
SGL_LAUNCH="$FAKE" CONC=64 bash $K/final_eval.sh --with-test --out $E/out base=$A/models/Qwen3-4B-Instruct-2507 > $E/gold.log 2>&1
st "gold rc=$? $(( $(date +%s) - t ))s"

# 3) text policy (every 5th item answers in text) on dev, as a second "model" for compare.py
t=$(date +%s)
SGL_LAUNCH="$FAKE --policy text" CONC=64 bash $K/final_eval.sh --sets dev --out $E/out textpol=$A/models/Qwen3-4B-Instruct-2507 > $E/text.log 2>&1
st "textpolicy rc=$? $(( $(date +%s) - t ))s"

# 4) torch_dist model through the pipeline (conversion + check + delete), 40 items of val
t=$(date +%s)
SGL_LAUNCH="$FAKE" LIMIT=40 CONV_THREADS=6 bash $K/final_eval.sh --sets val --out $E/out rl19=$A/ckpt/retool_rl_smoke/dist/iter_0000019 > $E/dist.log 2>&1
st "dist rc=$? $(( $(date +%s) - t ))s tmp_left=$(ls $K/tmp | tr '\n' ' ')"

# 5) interruption: TERM final_eval.sh in the middle of a set -> no tagged process left; rerun resumes
SGL_LAUNCH="$FAKE" CONC=8 bash $K/final_eval.sh --sets dev --out $E/out killme=$A/models/Qwen3-4B-Instruct-2507 > $E/kill1.log 2>&1 &
P=$!
for i in $(seq 1 120); do [ -s $E/out/killme/dev/trajectories.jsonl.partial ] && break; sleep 0.5; done
sleep 3
kill -TERM $P; wait $P; rc=$?
sleep 2
left=$(for p in /proc/[0-9]*; do tr '\0' '\n' < $p/environ 2>/dev/null | grep -q '^ARL_EVAL_SGL_TAG=' && echo ${p#/proc/}; done | tr '\n' ' ')
st "kill rc=$rc partial_lines=$(wc -l < $E/out/killme/dev/trajectories.jsonl.partial) leftover_tagged=[$left] port_open=$(curl -s -m 2 127.0.0.1:30199/health_generate >/dev/null && echo yes || echo no) status=$(cat $A/state/eval/final_eval.status)"
SGL_LAUNCH="$FAKE" CONC=64 bash $K/final_eval.sh --sets dev --out $E/out killme=$A/models/Qwen3-4B-Instruct-2507 > $E/kill2.log 2>&1
st "resume rc=$? $(grep -m1 'already done' $E/kill2.log)"

# 6) compare.py on these outputs + training-log curves of the smoke runs
python $K/compare.py report --root $E/out --set dev --pairs base:textpol,base:killme --B 2000 --json $E/compare_dev.json --md $E/compare_dev.md > $E/compare.log 2>&1
st "compare rc=$?"
for G in A B C; do
  python $K/compare.py curves --run-dir $A/ckpt/sqlrl_smoke/$G --group $G --out-prefix $E/curves/smoke_$G >> $E/curves.log 2>&1
  st "curves $G rc=$?"
done

# 7) DRY of the planned post-training run (paths that will exist after training)
bash $K/final_eval.sh --dry --with-test --out $A/eval/final base=$A/models/Qwen3-4B-Instruct-2507 \
  A_it89=$A/ckpt/sqlrl_A_s1234/dist/iter_0000089 B_it89=$A/ckpt/sqlrl_B_s1234/dist/iter_0000089 \
  C_it89=$A/ckpt/sqlrl_C_s1234/dist/iter_0000089 > $E/dry_best.txt 2>&1
st "dry_best rc=$?"
bash $K/final_eval.sh --dry --out $A/eval/final A_it149=$A/ckpt/sqlrl_A_s1234/dist/iter_0000149 \
  B_it149=$A/ckpt/sqlrl_B_s1234/dist/iter_0000149 C_it149=$A/ckpt/sqlrl_C_s1234/dist/iter_0000149 > $E/dry_final.txt 2>&1
st "dry_final rc=$?"
st "done $(date -Is)"
