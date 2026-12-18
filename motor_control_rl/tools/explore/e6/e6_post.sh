#!/bin/bash
# E6 post-processing (same readouts as E5b, v3 start). Waits for the RL run to end, then: reward trend -> merge fidelity -> merged dir -> probes through a
# run-time LoRA server and through the merged model -> views -> packs. Blind rule: probe stdout goes to files that are not
# read; the views below use L3 columns and answers only.
A=/root/autodl-tmp; S=$A/r2-sft3/v3; X=$A/r2-sft3/e6; K=$A/r2-kit; TOOLS=$A/r2-sft3/tools; TRUSTED=$A/r2-deploy61/trusted; HC=$A/r2-hostcheck
P=$X/post; AD=$X/runs/rl-hi/final_adapter; M1=$A/r2-sft3/v3/t0/probe/sft-hi; mkdir -p $P/logs $P/probe; LOG=$P/post.log; PG=
note() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fin() { date '+%F %T' > $X/state/POST_DONE; note "post done ($1)"; exit ${2:-0}; }
note "waiting for the RL run to end"
for i in $(seq 600); do [ -e $X/state/RL_ENDED ] && break; sleep 30; done
[ -e $X/state/RL_ENDED ] || fin "RL_ENDED never appeared" 1
set +u; source $A/r2-env61.sh >/dev/null 2>&1
export R2_TASKSET=v6 MAX_PROMPT_LENGTH=5120 R2_RUNTIME_DIR=$TRUSTED/runtime WANDB_MODE=offline
export R2_SERVE_HOST=127.0.0.1 R2_SERVE_PORT=8011 OPENAI_BASE_URL=http://127.0.0.1:8011/v1 OPENAI_API_KEY=explore
python3 $K/ledger_view.py $X/runs/rl-hi --block 10 --slope > $P/ledger_view.txt 2>&1
bash $K/wandb_pack.sh $A/motor-r2-e6-wandb.tar.gz $X >> $LOG 2>&1
if [ ! -f $AD/adapter_model.safetensors ]; then note "no final_adapter: the RL run did not finish; contents: $(ls $X/runs/rl-hi 2>&1 | tr '\n' ' ')"; fin "no adapter" 2; fi
note "adapter sha256 $(sha256sum $AD/adapter_model.safetensors | cut -c1-16), $(stat -c %s $AD/adapter_model.safetensors) bytes"
cd $TRUSTED
python $HC/render_prompts.py $S/merged $M1/probe_rows.jsonl $P/prompts.jsonl > $P/logs/render.log 2>&1; note "prompts rc=$? $(tail -n 1 $P/logs/render.log | cut -c1-80)"
CUDA_VISIBLE_DEVICES=0 python $HC/merge_fidelity.py --base $S/merged --adapter $AD --prompts $P/prompts.jsonl --out $P/merge_fidelity.json > $P/merge_fidelity.txt 2> $P/logs/fidelity.err
note "fidelity rc=$? $(grep -a '^LOGIT' $P/merge_fidelity.txt | cut -c1-240)"
if [ ! -f $P/merged/MERGE_INFO.json ]; then rm -rf $P/merged
  python $TOOLS/sft_merge.py --base $S/merged --adapter $AD --out $P/merged > $P/logs/merge.log 2>&1; note "merge rc=$? (3 = self-check not met; the merged dir is still written) $(tail -n 1 $P/logs/merge.log | cut -c1-200)"; fi
probe() { local o=$P/probe/$1; shift; [ -f $o/probe_summary.json ] && return 0
  (cd $TRUSTED && python $TOOLS/sft_probe.py --out $o --n-tasks-per-cell 10 --no-val --policy openai --variant hi "$@") > $P/logs/probe-$(basename $o).log 2>&1
  note "probe $(basename $o) rc=$?"; }
ready() { local t=0; until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" $OPENAI_BASE_URL/models >/dev/null; do
    kill -0 $PG 2>/dev/null || return 1; ((t++ >= 180)) && return 1; sleep 5; done; }
stopsrv() { [ -n "$PG" ] || return 0; kill -TERM -- -$PG 2>/dev/null; for _ in $(seq 40); do kill -0 -- -$PG 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$PG 2>/dev/null; PG=; sleep 3; }
( cd $TRUSTED && CUDA_VISIBLE_DEVICES=0 exec setsid python -m vllm.entrypoints.openai.api_server --model $S/merged --served-model-name r2-sftbase \
    --host 127.0.0.1 --port 8011 --api-key $OPENAI_API_KEY --max-model-len 6144 --gpu-memory-utilization 0.85 --seed 42 \
    --enable-lora --max-lora-rank 64 --lora-modules r2-e6=$AD ) > $P/logs/serve-lora.log 2>&1 & PG=$!
if ready; then note "run-time LoRA server ready"
  OPENAI_MODEL=r2-e6 probe lora-t0-hi --samples 3 --temperature 0
  OPENAI_MODEL=r2-e6 probe lora-t1-hi --samples 8
  OPENAI_MODEL=r2-sftbase probe sftbase-t0-hi --samples 3 --temperature 0
else note "run-time LoRA server did not become ready"; fi
stopsrv
if [ -f $P/merged/config.json ]; then
  ( cd $TRUSTED && CUDA_VISIBLE_DEVICES=0 R2_EVAL_MODEL_PATH=$P/merged OPENAI_MODEL=r2-merged exec setsid python -m rl.autodl.serve ) > $P/logs/serve-merged.log 2>&1 & PG=$!
  if ready; then note "merged-model server ready"; OPENAI_MODEL=r2-merged probe merged-t0-hi --samples 3 --temperature 0; else note "merged-model server did not become ready"; fi
  stopsrv
fi
{ echo "== reference: pi_SFT v3 at its temperature-0 gate probe (official serve path)"; python3 $K/robust_rows.py $M1
  echo "== after 50 steps, temperature 0, 3 angles"; python3 $K/robust_rows.py $P/probe/sftbase-t0-hi $P/probe/lora-t0-hi $P/probe/merged-t0-hi
  echo "== after 50 steps, temperature 1 x 8 (L3 columns only)"; python3 $K/probe_view.py --rl $P/probe/lora-t1-hi
  echo "== same greedy answer? run-time LoRA vs merged"; python3 $HC/ans_agree.py $P/probe/lora-t0-hi $P/probe/merged-t0-hi
  echo "== same greedy answer? pi_SFT v3 through the LoRA server vs its gate probe"; python3 $HC/ans_agree.py $P/probe/sftbase-t0-hi $M1
  echo "== same greedy answer? step-50 policy vs pi_SFT"; python3 $HC/ans_agree.py $P/probe/lora-t0-hi $M1
} > $P/SUMMARY.txt 2>&1
(cd $TRUSTED && python $HC/arith_report.py base-t0=$P/probe/sftbase-t0-hi lora-t0=$P/probe/lora-t0-hi merged-t0=$P/probe/merged-t0-hi lora-t1=$P/probe/lora-t1-hi 2>&1 | grep -v v6_l3_preflight) > $P/arith.txt
python3 $HC/mult_view.py $M1 $P/probe/sftbase-t0-hi $P/probe/lora-t0-hi $P/probe/merged-t0-hi $P/probe/lora-t1-hi > $P/mult_view.txt 2>&1
{ echo "temperature 1 x 8, hi prompt: start (gate probe) vs after 50 steps (run-time LoRA)"; python3 $HC/l3r_view.py $A/r2-sft3/v3/probe/sft-hi $P/probe/lora-t1-hi
  echo "temperature 0: start (gate probe) / start through the LoRA server / after 50 steps (LoRA) / after 50 steps (merged)"; python3 $HC/l3r_view.py $M1 $P/probe/sftbase-t0-hi $P/probe/lora-t0-hi $P/probe/merged-t0-hi; } > $P/l3r_view.txt 2>&1
tail -c 20000 $X/logs/rl-hi.log > $P/logs/rl-hi.tail.log 2>/dev/null
tar -czf $A/motor-r2-e6-results.tar.gz -C $A --exclude='*.safetensors' --exclude='merged' --exclude='serve-*.log' --exclude='prompts.jsonl' \
  r2-sft3/e6/post r2-sft3/e6/state r2-sft3/e6/runs/rl-hi/rewards.jsonl 2>> $LOG
note "packed results $(stat -c %s $A/motor-r2-e6-results.tar.gz 2>/dev/null) bytes; wandb $(stat -c %s $A/motor-r2-e6-wandb.tar.gz 2>/dev/null) bytes"
fin "ok" 0
