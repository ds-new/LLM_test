#!/usr/bin/env bash
# results_pack.sh OUT.tar.gz - pack the SMALL result files of the 2026-12-10/11 exploration for an off-instance backup
# (logs, state, ledgers, metrics, probe outputs, manifests, configs, scripts). No weights, checkpoints, rollouts or SFT data.
# vLLM serve logs are left out (they echo the local API key). Read-only on the sources. The C-lo ledger holds its own (L1h) reward only; C-lo answers (rollouts) are not packed.
set -uo pipefail
OUT=$1; cd /root/autodl-tmp || exit 1
tar czf "$OUT" --ignore-failed-read --warning=no-file-changed \
  --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' --exclude='*.parquet' --exclude='sft.jsonl' \
  --exclude='rollouts' --exclude='validation' --exclude='checkpoints' --exclude='adapters' --exclude='merged/model*' \
  --exclude='tokenizer.json' --exclude='vocab.json' --exclude='merges.txt' --exclude='__pycache__' --exclude='runtime' \
  --exclude='serve-*.log' --exclude='tools6.tar.xz' --exclude='t6_0*' --exclude='r2-wandb-pack.*' \
  r2-sft r2-sft2 r2-env61 r2-env61.sh r2-env61x.sh r2base-prep r2-learn-runs r2-learn-env.sh 2>/dev/null
echo "packed: $OUT  $(stat -c %s "$OUT") bytes  sha256=$(sha256sum "$OUT" | cut -c1-64)  files=$(tar tzf "$OUT" | wc -l)"
tar tzvf "$OUT" | sort -k3 -n -r | head -n 8 | awk '{print "  "$3, $6}'
