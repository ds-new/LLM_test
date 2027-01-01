#!/usr/bin/env bash
# pack_wandb_0101.sh - one-off wandb pack of the four t0101 loop-ablation runs (wandb project lm05b-ablations), for
# the user's ~/Downloads (their standing wish: a tar.gz whose top-level folder is wandb/), synced on the Mac with
#   cd ~/Downloads && tar xzf lm05b-ablations-0101_wandb.tar.gz && wandb sync --project lm05b-ablations wandb/offline-run-20270101_*
# The packs under wandb_offline/ made by lm05b_agents/wandb_pack_loop.sh hold only tiny_* and proxy_* runs, so the
# t0101 runs need their own pack, as the t1231 runs did (decisions 12-31 17:15 (2)). Run it after all four runs have
# DONE and before pack_records_0101.sh, which then includes it. Reads runs/t0101_*/wandb/offline-run-*; writes only
# /root/autodl-tmp/wandb_offline/lm05b-ablations-0101_wandb.tar.gz, through a temp folder on the data disk that it
# removes; refuses if the pack exists, a run has no DONE or no wandb folder, or it finds other than one offline run
# per run. v2 (18:58, before any use): the wandb-folder check, after the red team's end-of-run review (m6).
#   cd /root/autodl-tmp/lm05b_agents/abl_0101 && nice -n 19 ionice -c3 bash pack_wandb_0101.sh > records/pack_wandb_0101.log 2>&1
set -euo pipefail
R=/root/autodl-tmp
OUT=$R/wandb_offline/lm05b-ablations-0101_wandb.tar.gz
RUNS="t0101_l2_mid4x2 t0101_l3_dense12 t0101_l1_loop4x2 t0101_l0_dense4"
if [ -e "$OUT" ]; then echo "refused: $OUT exists"; exit 2; fi
for r in $RUNS; do
  if [ ! -f "$R/runs/$r/DONE" ]; then echo "refused: $r has no DONE"; exit 2; fi
  if [ ! -d "$R/runs/$r/wandb" ]; then echo "refused: $r has no wandb folder"; exit 2; fi
  n=$(find "$R/runs/$r/wandb" -mindepth 1 -maxdepth 1 -type d -name 'offline-run-*' | wc -l)
  if [ "$n" -ne 1 ]; then echo "refused: $r has $n offline runs, expected 1"; exit 2; fi
done
STAGE=$(mktemp -d -p "$R" wandb_pack_0101.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/wandb"
for r in $RUNS; do
  find "$R/runs/$r/wandb" -mindepth 1 -maxdepth 1 -type d -name 'offline-run-*' -exec cp -r {} "$STAGE/wandb/" \;
done
tar czf "$OUT" -C "$STAGE" wandb
echo "[pack] $(date '+%F %T') $(stat -c %s "$OUT") B sha256 $(sha256sum "$OUT" | cut -c1-16)"
tar tzf "$OUT" | awk -F/ '$2 != "" {print $2}' | LC_ALL=C sort -u
