#!/bin/bash
# SFT v3 (exploratory, train split only): data -> SFT -> merge -> probes at T=1 x8 and T=0 x3 (hi/lo/mf) -> acceptance gate.
# The gate decides: pass -> state/ACCEPT.rc = 0. Nothing after the gate is started from here.
A=/root/autodl-tmp; S2=$A/r2-sft; V=$A/r2-sft3/v3; TOOLS=$A/r2-sft3/tools; HC=$A/r2-hostcheck; M1=$A/r2-sft3/t0/probe
mkdir -p $V/state $V/probe; ln -sfn $TOOLS $V/tools
note() { echo "$(date '+%F %T') $*" | tee -a $V/state/v3.log; }
fin() { date '+%F %T' > $V/state/V3_DONE; note "v3_run finished ($1)"; exit ${2:-0}; }
set +u; source $A/r2-env61.sh >/dev/null 2>&1
export CMD_DATA="python $TOOLS/build_sft_data_v3.py" CMD_SFT="python -m torch.distributed.run --nproc_per_node 2 $TOOLS/sft_train.py" WANDB_NAME=sft-v3
[ -e $V/probe/classical ] || ln -sfn $S2/probe/classical $V/probe/classical   # T=1 classical/base probes exist from 12-10
[ -e $V/probe/base-hi ] || ln -sfn $S2/probe/base-hi $V/probe/base-hi
for st in data sft merge probe; do
  ROOT=$V DATA_ARGS="${V3_DATA_ARGS:-}" bash $TOOLS/run_explore.sh $st; rc=$?; note "stage $st rc=$rc"
  [ $rc = 0 ] || fin "stopped at $st" 1
  if [ $st = data ] && [ -s $V/state/EXPECT_DATA_SHA ]; then s=$(sha256sum $V/data/sft.jsonl | cut -c1-64)   # same file as the checked dry run?
    [ "$s" = "$(cat $V/state/EXPECT_DATA_SHA)" ] || fin "data sha $s differs from the dry run" 1; note "data sha matches the dry run"; fi
done
T0=$V/t0; mkdir -p $T0/probe; for d in tools merged data; do ln -sfn $V/$d $T0/$d; done
[ -e $T0/probe/classical ] || ln -sfn $M1/classical $T0/probe/classical         # T=0 classical/base probes exist from M1
[ -e $T0/probe/base-hi ] || ln -sfn $M1/base-hi $T0/probe/base-hi
ROOT=$T0 PROBE_ARGS="--temperature 0 --samples 3" bash $TOOLS/run_explore.sh probe; rc=$?; note "T=0 probes rc=$rc"
[ $rc = 0 ] || fin "T=0 probes failed" 1
cd $A/r2-deploy61/trusted
python $HC/accept_v3.py --t0 $T0/probe/sft-hi $T0/probe/sft-lo $T0/probe/sft-mf --t1 $V/probe/sft-hi $V/probe/sft-lo $V/probe/sft-mf --out $V/ACCEPT.json > $V/ACCEPT.raw 2>&1; rc=$?
grep -v v6_l3_preflight $V/ACCEPT.raw > $V/ACCEPT.txt; echo $rc > $V/state/ACCEPT.rc
note "acceptance rc=$rc: $(tail -n 1 $V/ACCEPT.txt)"
python $HC/arith_report.py t0-hi=$T0/probe/sft-hi t0-lo=$T0/probe/sft-lo t0-mf=$T0/probe/sft-mf t1-hi=$V/probe/sft-hi t1-lo=$V/probe/sft-lo t1-mf=$V/probe/sft-mf 2>&1 | grep -v v6_l3_preflight > $V/ARITH.txt
bash $A/r2-kit/wandb_pack.sh $A/motor-r2-sft-v3-wandb.tar.gz $V >> $V/state/v3.log 2>&1
tar -czf $A/motor-r2-sft-v3-results.tar.gz -C $A --exclude='*.safetensors' --exclude='merged' --exclude='serve-*.log' --exclude='sft.jsonl' --exclude='wandb' --exclude='ckpt*' r2-sft3/v3/ACCEPT.txt r2-sft3/v3/ACCEPT.json r2-sft3/v3/ARITH.txt r2-sft3/v3/state r2-sft3/v3/probe r2-sft3/v3/t0/probe r2-sft3/v3/data/manifest.json r2-sft3/v3/adapter/sft_summary.json r2-sft3/v3/adapter/metrics.jsonl 2>> $V/state/v3.log
fin "gate rc=$rc" $rc
