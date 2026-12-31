#!/bin/bash
# sft3_chain.sh -- H-r2-19 (EVAL_PLAN deviation 10): a further SFT round on oracle demonstrations + harvested RL
# trajectories. Queued behind rl3_chain.sh (RL run + its two final evaluations) and sft2_eval.sh.
#   1) CPU: fin_harvest.py over the full trace of the RL run (default rules: train sessions, all K questions correct,
#      no invalid / recovered / text turn, required information present at submit, <= 2 per session), merged after
#      the oracle file -> data/finqa_open/sft_mix_k3.jsonl
#   2) SFT finsft3_mix_k3_s1: initial weights = SFT2 step 72, 3 passes over the merged file, evaluation + checkpoint
#      at every pass end, best by in-training evaluation kept (ckpt_keeper.py)
#   3) the kept checkpoint twice on the full validation split
# First failure stops the chain. Never touches the test split.
# Env: DRY=1 (print the train command only; no waiting, no harvest).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
D=$R2/data/finqa_open; BASE=$ARL/models/Qwen3-4B-Instruct-2507
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
RL=finrl_sftrl11c_SP_k3_s1; SFT2=finsft2_train_k3_s1; SFT2_STEP=71; SFT3=finsft3_mix_k3_s1
MIX=$D/sft_mix_k3.jsonl; ORACLE=$D/sft_tok_k3.jsonl; TRACE=$C/$RL/trace/trace.jsonl
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log
PASSES=3; BATCH=64
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "SFT3CHAIN STOP: $*"; exit 3; }
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
after_start(){ awk -v k="RL3CHAIN START rl=$RL" 'index($0,k){f=1;next} f' $ST; }
wait_gpu(){
  local m=99999 i
  for i in $(seq 1 60); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${m:-99999}" -lt 2000 ] && break
    sleep 5
  done
  log "gpu max used MiB: $m"
  [ "${m:-99999}" -lt 2000 ]
}
keeper_start(){ # run_dir [--drop-hf]
  rm -f "$1/.keeper_stop"
  nohup nice -n 10 python3 $KEEPER "$@" --stop-file "$1/.keeper_stop" --log $CLOG >> "$1/keeper.log" 2>&1 < /dev/null &
  KPID=$!
}
keeper_finish(){ # run_dir [--drop-hf]: stop the loop, wait for the exporter, one last pass
  touch "$1/.keeper_stop"
  local i; for i in $(seq 1 20); do kill -0 $KPID 2>/dev/null || break; sleep 3; done
  sleep 25
  python3 $KEEPER "$@" --once --log $CLOG >> "$1/keeper.log" 2>&1
}
jget(){ python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(eval(sys.argv[2],{'d':d}))" "$1" "$2"; }
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
[ "$(md5sum < $V11/run_finsft.sh | cut -c1-32)" = 826b9801a76695ec4d5f9c2281eb50b9 ] || stop "run_finsft.sh md5 mismatch"
[ "$(md5sum < $V11/fin_harvest.py | cut -c1-32)" = d4b6007d84aa93eca247c515451965cd ] || stop "fin_harvest.py md5 mismatch"
[ -f $KEEPER ] || stop "missing $KEEPER"
[ -d $C/$SFT2/dist/iter_$(printf %07d $SFT2_STEP) ] || stop "missing the SFT2 checkpoint"
E=40
if [ "$DRY" != 1 ]; then
  log "SFT3CHAIN WAIT: queued behind the RL chain and the SFT2 evaluation"
  n=0
  while :; do
    after_start | grep -q '\] SFT2EVAL DONE' && break
    after_start | grep -qE '\] (RL3CHAIN|SFT2EVAL) STOP' && stop "an earlier stage stopped with a failure; SFT3 not started"
    sleep 20; n=$((n+1))
    [ $n -gt 900 ] && stop "timeout (5 h) waiting for the earlier stages"
  done
  sleep 10
  [ -f $C/$RL/DONE ] || stop "$RL has no DONE"
  log "SFT3CHAIN START sft=$SFT3 init=$SFT2 step $((SFT2_STEP+1)) data=oracle+harvest($RL) passes=$PASSES switches=${SW[*]}"

  # ---- 1: harvest (CPU)
  if [ -s $MIX ] && [ -s ${MIX%.jsonl}.stats.json ] && [ -f $D/sft_mix_k3.DONE ]; then
    log "harvest: skip (done)"
  else
    ( source /root/arl_env/activate.sh; export TOKENIZERS_PARALLELISM=false
      python3 $V11/fin_harvest.py --trace $TRACE --data $D/train_k3.jsonl --pages $D/pages.jsonl --model $BASE \
          --out $MIX --merge-oracle $ORACLE ) > $R2/logs/harvest_sft3.log 2>&1
    rc=$?
    [ $rc -eq 0 ] || stop "harvest failed rc=$rc (see logs/harvest_sft3.log)"
    touch $D/sft_mix_k3.DONE
  fi
  S=${MIX%.jsonl}.stats.json
  ACC=$(jget $S "d['accepted']"); ROWS=$(jget $S "d['total_rows']"); ORC=$(jget $S "d['oracle_rows']")
  FAIL=$(jget $S "sum(d['rebuild_failed'].values())")
  CAND=$(jget $S "d['accepted']+d['rejected'].get('duplicate_tokens',0)+d['rejected'].get('per_sid_cap',0)+sum(d['rebuild_failed'].values())")
  log "harvest: input=$(jget $S "d['input_trajectories']") accepted=$ACC sessions=$(jget $S "d['sessions_covered']") rebuild_failed=$FAIL of $CAND oracle=$ORC total_rows=$ROWS"
  [ "$ORC" = 1486 ] || stop "oracle rows $ORC != 1486"
  [ "$ACC" -ge 300 ] || stop "only $ACC harvested trajectories"
  [ $((FAIL*10)) -le "$CAND" ] || stop "rebuild failures $FAIL of $CAND (> 10%)"
  [ "$(wc -l < $MIX)" = "$ROWS" ] || stop "row count of $MIX differs from the stats"
  E=$(( (ROWS + BATCH - 1) / BATCH ))
fi
STEPS=$((PASSES*E))

# ---- 2: SFT from the SFT2 weights on the merged file
if [ -f $C/$SFT3/DONE ]; then
  log "skip $SFT3 (DONE)"
else
  [ -e $C/$SFT3/dist/latest_checkpointed_iteration.txt ] && stop "$SFT3 already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 24 ] || stop "only ${g} G free before the SFT run"
    wait_gpu || stop "GPUs not free before the SFT run"
    mkdir -p $C/$SFT3; keeper_start $C/$SFT3 --drop-hf
  fi
  log "sft $SFT3 start (free ${g}G) steps=$STEPS (= $PASSES x $E) eval/save every $E"
  env "${SW[@]}" DRY=$DRY RUN_NAME=$SFT3 MODE=train SEED=1 SFT_DATA=$MIX REF_LOAD=$C/$SFT2/dist \
      EXTRA_ARGS="--ref-ckpt-step $SFT2_STEP" NUM_ROLLOUT=$STEPS SAVE_INTERVAL=$E EVAL_INTERVAL=$E \
      bash $V11/run_finsft.sh > $R2/logs/sft_$SFT3.out 2>&1
  rc=$?
  log "sft $SFT3 end rc=$rc"
  if [ "$DRY" != 1 ]; then
    keeper_finish $C/$SFT3 --drop-hf
    [ $rc -eq 0 ] || stop "failure in $SFT3"
    [ -s $C/$SFT3/BEST ] || stop "$SFT3: no evaluated checkpoint"
    touch $C/$SFT3/DONE
  else
    [ $rc -eq 0 ] || stop "failure in $SFT3 (dry)"
  fi
fi
[ "$DRY" = 1 ] && { log "SFT3CHAIN DONE (dry)"; exit 0; }
read -r BSTEP BEV < $C/$SFT3/BEST
EVS=$(grep -o '"eval/val": *[0-9.eE+-]*' $C/$SFT3/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' ')
log "sft3 evals (sub96, v1.1 env): $EVS kept: step $((BSTEP+1)) eval $BEV"
# the evaluation before training must reproduce the SFT2 model (0.573 +- noise); far below = initial weights not loaded
awk -v a="$(echo $EVS | cut -d' ' -f1)" 'BEGIN{exit !(a+0 >= 0.45)}' || stop "evaluation before training is below 0.45: initial weights not loaded?"

# ---- 3: the kept checkpoint on the full validation split, twice
for rep in a b; do
  O=$R2/eval/sft3_final_$rep; S=$R2/state/posteval_sft3_final_$rep
  if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then log "sft3 final eval $rep: skip (done)"; continue; fi
  wait_gpu || stop "GPUs not free before sft3 final eval $rep"
  log "sft3 final eval $rep start (full val_k3, v1.1 env)"
  env "${SW[@]}" MIN_FREE_GB=9 MODELS="sft3_best=$C/$SFT3/dist/iter_$(printf %07d $BSTEP)" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
      STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_sft3_$rep.out 2>&1
  log "sft3 final eval $rep end rc=$?"
  grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "sft3 final eval $rep did not finish"
  f=$O/sft3_best/val_k3/summary.json
  log "sft3 final eval $rep: acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//') strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//')"
done
log "SFT3CHAIN DONE"
