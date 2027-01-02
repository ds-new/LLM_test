#!/usr/bin/env bash
# pack_wandb_0102.sh - one-off wandb pack of the six t0102 runs (the four linear-attention ablations and the two MoE
# comparison runs; wandb project lm05b-ablations), for the user's ~/Downloads (their standing wish: a tar.gz whose
# top-level folder is wandb/), synced on the Mac with
#   cd ~/Downloads && tar xzf lm05b-ablations-0102_wandb.tar.gz && wandb sync --project lm05b-ablations wandb/offline-run-20270102_*
# As pack_wandb_0101.sh (the packs that run_train.sh leaves in /root/autodl-tmp/wandb_offline_*.tar.gz are not
# per-project). Run it after all six runs have DONE, before pack_records_0102.sh (which leaves the wandb packs out). Reads
# runs/t0102_*/wandb/offline-run-*; writes only /root/autodl-tmp/wandb_offline/lm05b-ablations-0102_wandb.tar.gz,
# through a temp folder on the data disk that it removes; refuses if the pack exists, a run has no DONE or no wandb
# folder, or it finds other than one offline run per run. v2 (17:25, before any use; red team rt_check_0102_endrun I1):
# the staged folders are scanned (binary files too) for a token-like string (ghp_, hf_ followed by 30 or more
# characters, sk- followed by 20 or more, an _xsrf= value of 16 or more characters, a ?token= or &token= of 20 or
# more hex digits) before the tar; any hit refuses the pack, with the file names only in
# wandb_offline/lm05b-ablations-0102_wandb.scan.txt (empty when clean). v3 (17:35, before any use; recheck r2, r4):
# a failed scan (grep status above 1) refuses instead of counting as clean, and the JSON form "_xsrf": "value" is
# caught too.
#   cd /root/autodl-tmp/lm05b_agents/abl_0102 && nice -n 19 ionice -c3 bash pack_wandb_0102.sh > records/pack_wandb_0102.log 2>&1
set -euo pipefail
R=${PACK_ROOT:-/root/autodl-tmp}
OUT=$R/wandb_offline/lm05b-ablations-0102_wandb.tar.gz
RUNS="t0102_gdn2 t0102_gdn_wide t0102_kda t0102_base t0102_moe t0102_dense3"
if [ -e "$OUT" ]; then echo "refused: $OUT exists"; exit 2; fi
for r in $RUNS; do
  if [ ! -f "$R/runs/$r/DONE" ]; then echo "refused: $r has no DONE"; exit 2; fi
  if [ ! -d "$R/runs/$r/wandb" ]; then echo "refused: $r has no wandb folder"; exit 2; fi
  n=$(find "$R/runs/$r/wandb" -mindepth 1 -maxdepth 1 -type d -name 'offline-run-*' | wc -l)
  if [ "$n" -ne 1 ]; then echo "refused: $r has $n offline runs, expected 1"; exit 2; fi
done
mkdir -p "$R/wandb_offline"
STAGE=$(mktemp -d -p "$R" wandb_pack_0102.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/wandb"
for r in $RUNS; do
  find "$R/runs/$r/wandb" -mindepth 1 -maxdepth 1 -type d -name 'offline-run-*' -exec cp -r {} "$STAGE/wandb/" \;
done
PAT='ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|_xsrf=[0-9A-Za-z|%:._-]{16,}|_xsrf" *: *"[0-9A-Za-z|%:._-]{16,}|[?&]token=[0-9a-f]{20,}'
SCAN=$R/wandb_offline/lm05b-ablations-0102_wandb.scan.txt
set +e
( cd "$STAGE" && grep -rlaE "$PAT" wandb ) > "$STAGE/scan.tmp"
st=$?
set -e
if [ "$st" -gt 1 ]; then echo "refused: the scan failed (grep status $st)"; exit 2; fi
LC_ALL=C sort "$STAGE/scan.tmp" > "$SCAN"
if [ -s "$SCAN" ]; then echo "refused: $(wc -l < "$SCAN") staged files contain a token-like string (names only in $SCAN)"; exit 2; fi
echo "[scan] $(find "$STAGE/wandb" -type f | wc -l) staged files scanned, 0 hits"
tar czf "$OUT" -C "$STAGE" wandb
echo "[pack] $(date '+%F %T') $(stat -c %s "$OUT") B sha256 $(sha256sum "$OUT" | cut -c1-16)"
tar tzf "$OUT" | awk -F/ '$2 != "" {print $2}' | LC_ALL=C sort -u
