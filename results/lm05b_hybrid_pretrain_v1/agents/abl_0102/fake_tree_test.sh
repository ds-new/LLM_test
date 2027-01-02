#!/usr/bin/env bash
# Test of pack_wandb_0102.sh v2 and pack_records_0102.sh v2 on a fake tree (container only; PACK_ROOT points them at
# it). Fake tokens are built at run time, so this file itself holds none.
set -u
T=$(mktemp -d /tmp/fake0102.XXXXXX); S=$(cd "$(dirname "$0")" && pwd)
TOK_HF="hf_$(printf 'A%.0s' $(seq 34))"; TOK_XS="_xsrf=2|$(printf 'b%.0s' $(seq 20))|1700000000"
for r in t0102_gdn2 t0102_gdn_wide t0102_kda t0102_base t0102_moe t0102_dense3; do
  mkdir -p $T/runs/$r/wandb/offline-run-20270102_1200-$r/files; echo "{}" > $T/runs/$r/wandb/offline-run-20270102_1200-$r/files/config.yaml
  printf 'bin\000data\001' > $T/runs/$r/wandb/offline-run-20270102_1200-$r/run-x.wandb
  echo x > $T/runs/$r/DONE; echo '{"step":1}' > $T/runs/$r/metrics.jsonl; echo '{}' > $T/runs/$r/config.json; echo id > $T/runs/$r/wandb_run_id.txt
  mkdir -p $T/runs/$r/ckpt; echo big > $T/runs/$r/ckpt/model.pt
done
mkdir -p $T/lm05b_agents/abl_0102/records $T/lm05b_agents/abl_0101/tree_mod $T/lm05b_agents/x/__pycache__ $T/logs $T/eval/a $T/wandb_offline
echo ok > $T/lm05b_agents/abl_0102/records/a.txt
echo "cookie $TOK_XS" > $T/lm05b_agents/abl_0102/records/leak_xsrf.txt
echo "the scan left out the packer (its pattern text contains _xsrf=), which is in the package" > $T/lm05b_agents/decisions.md
printf 'bin\000%s\001' "$TOK_HF" > $T/lm05b_agents/abl_0102/records/leak_binary.bin
echo addr > $T/lm05b_agents/ms_upload_1605.log; echo t > $T/lm05b_agents/abl_0101/tree_mod/f.py; echo c > $T/lm05b_agents/x/__pycache__/c.pyc
echo log > $T/logs/train_1.log; echo r > $T/eval/a/results.json; echo s > $T/eval/a/samples_boolq.jsonl; echo w > $T/wandb_offline/old.tar.gz
cp $S/pack_records_0102.sh $S/pack_wandb_0102.sh $T/lm05b_agents/abl_0102/
echo "== wandb pack"; PACK_ROOT=$T bash $S/pack_wandb_0102.sh; echo rc=$?; echo "scan file bytes: $(stat -c %s $T/wandb_offline/lm05b-ablations-0102_wandb.scan.txt)"
echo "== again (exists)"; PACK_ROOT=$T bash $S/pack_wandb_0102.sh; echo rc=$?
mv $T/wandb_offline/lm05b-ablations-0102_wandb.tar.gz $T/wp.tgz
rm $T/runs/t0102_moe/DONE; echo "== no DONE"; PACK_ROOT=$T bash $S/pack_wandb_0102.sh; echo rc=$?; echo x > $T/runs/t0102_moe/DONE
mv $T/runs/t0102_kda/wandb $T/kw; echo "== no wandb"; PACK_ROOT=$T bash $S/pack_wandb_0102.sh; echo rc=$?; mv $T/kw $T/runs/t0102_kda/wandb
mkdir -p $T/runs/t0102_base/wandb/offline-run-20270102_1300-extra; echo "== two offline runs"; PACK_ROOT=$T bash $S/pack_wandb_0102.sh; echo rc=$?; rmdir $T/runs/t0102_base/wandb/offline-run-20270102_1300-extra
printf 'x\000%s\001' "$TOK_HF" > $T/runs/t0102_gdn2/wandb/offline-run-20270102_1200-t0102_gdn2/run-leak.wandb
echo "== token inside a staged wandb file (binary)"; PACK_ROOT=$T bash $S/pack_wandb_0102.sh 2>&1 | sed "s|$T|<T>|g"; echo rc=${PIPESTATUS[0]}; echo "-- scan file:"; cat $T/wandb_offline/lm05b-ablations-0102_wandb.scan.txt; echo "-- pack exists: $([ -e $T/wandb_offline/lm05b-ablations-0102_wandb.tar.gz ] && echo yes || echo no)"
rm $T/runs/t0102_gdn2/wandb/offline-run-20270102_1200-t0102_gdn2/run-leak.wandb
echo "== stage folders left: $(find $T -maxdepth 1 -name 'wandb_pack_0102.*' | wc -l)"; mv $T/wp.tgz $T/wandb_offline/lm05b-ablations-0102_wandb.tar.gz
echo "== records pack"; (cd $T/lm05b_agents/abl_0102 && PACK_ROOT=$T bash pack_records_0102.sh > $T/pack_records_0102.log 2>&1; echo rc=$?); sed "s|$T|<T>|g" $T/pack_records_0102.log
echo "-- scan"; cat $T/records_0102/scan.txt; echo "-- files"; cat $T/records_0102/files_records.txt; echo "-- manifest"; cat $T/records_0102/MANIFEST.txt; (cd $T/records_0102 && sha256sum -c SHA256SUMS)
echo "-- archive members matching ckpt|samples_|tree_mod|__pycache__|ms_upload|leak|wandb_offline: $(tar tzf $T/records_0102/lm05b_records_0102.tar.gz | grep -cE 'ckpt|samples_|tree_mod|__pycache__|ms_upload|leak|wandb_offline')"
echo "-- decisions.md and both packers in the archive: $(tar tzf $T/records_0102/lm05b_records_0102.tar.gz | grep -cE 'decisions.md|pack_records_0102.sh|pack_wandb_0102.sh')"
echo "== again (exists)"; (cd $T/lm05b_agents/abl_0102 && PACK_ROOT=$T bash pack_records_0102.sh 2>&1 | sed "s|$T|<T>|g"; echo rc=${PIPESTATUS[0]})
rm -rf $T
