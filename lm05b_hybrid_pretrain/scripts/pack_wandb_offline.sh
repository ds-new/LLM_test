#!/usr/bin/env bash
# Pack every offline wandb run under RUNS_DIR into one tar.gz whose top-level folder is `wandb/`.
# The archive is cumulative and mixes every project under RUNS_DIR (main runs and ablations), so do not sync it whole
# into one project; use the per-project packs of lm05b_agents/wandb_pack_loop.sh instead (see the results README):
#   cd ~/Downloads && tar xzf <pack> && wandb sync --project <lm05b or lm05b-ablations> wandb/offline-run-*
set -euo pipefail
RUNS_DIR=${RUNS_DIR:-/root/autodl-tmp/runs}
OUT_DIR=${OUT_DIR:-/root/autodl-tmp}
STAGE=$(mktemp -d)
mkdir -p "$STAGE/wandb"
found=0
while IFS= read -r -d '' d; do
  cp -r "$d" "$STAGE/wandb/"; found=1
done < <(find "$RUNS_DIR" -type d -name 'offline-run-*' -print0)
if [ "$found" = 0 ]; then echo "[pack] no offline wandb runs under $RUNS_DIR"; rm -rf "$STAGE"; exit 0; fi
ARCHIVE="$OUT_DIR/wandb_offline_$(date +%Y%m%d_%H%M%S).tar.gz"
tar czf "$ARCHIVE" -C "$STAGE" wandb
rm -rf "$STAGE"
echo "[pack] $ARCHIVE"
