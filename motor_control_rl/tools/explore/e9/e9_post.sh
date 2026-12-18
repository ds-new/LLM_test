#!/bin/bash
# E9 post-processing, blind: training-reward view (L1h side only) and wandb pack. No probes, no L3, no answer texts.
A=/root/autodl-tmp; X=$A/r2-sft3/e9; K=$A/r2-kit; P=$X/post; mkdir -p $P; LOG=$P/post.log
note() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fin() { date '+%F %T' > $X/state/POST_DONE; note "post done ($1)"; exit ${2:-0}; }
note "waiting for the RL run to end"
for i in $(seq 600); do [ -e $X/state/RL_ENDED ] && break; sleep 30; done
[ -e $X/state/RL_ENDED ] || fin "RL_ENDED never appeared" 1
python3 $K/ledger_view.py $X/runs/rl-lo --block 10 --slope > $P/ledger_view.txt 2>&1
bash $K/wandb_pack.sh $A/motor-r2-e9-wandb.tar.gz $X >> $LOG 2>&1
AD=$X/runs/rl-lo/final_adapter
if [ -f $AD/adapter_model.safetensors ]; then note "adapter sha256 $(sha256sum $AD/adapter_model.safetensors | cut -c1-16), $(stat -c %s $AD/adapter_model.safetensors) bytes (kept, not evaluated)"
else note "no final_adapter: the RL run did not finish; contents: $(ls $X/runs/rl-lo 2>&1 | tr '\n' ' ')"; fi
tail -c 6000 $X/state/progress.log > $P/progress.tail.txt 2>/dev/null
tar -czf $A/motor-r2-e9-results.tar.gz -C $A r2-sft3/e9/post r2-sft3/e9/state 2>> $LOG
note "packed results $(stat -c %s $A/motor-r2-e9-results.tar.gz 2>/dev/null) bytes; wandb $(stat -c %s $A/motor-r2-e9-wandb.tar.gz 2>/dev/null) bytes"
fin "ok" 0
