#!/usr/bin/env bash
# pack_records_0102.sh - pack the records that exist only on the instance into one archive on the data disk, before
# the 2027-01-02 shutdown, as pack_records_0101.sh did on 01-01 (they cannot reach the container in bulk: the browser
# console carries about 50,000 characters per call), for the user to download from JupyterLab. Reads only; writes
# nothing outside /root/autodl-tmp/records_0102, and refuses if that folder exists or less than 3 GiB are free.
#   records_0102/lm05b_records_0102.tar.gz: lm05b_agents/ (all agent records; left out: ms_upload_1605.log, which
#       holds API addresses, the 01-01 verification copy abl_0101/tree_mod/ and __pycache__), logs/,
#       runs/*/{metrics.jsonl,config.json,DONE,wandb_run_id.txt} (no checkpoints, no wandb folders) and eval/
#       without the lm-eval per-item samples (those are unchanged since 01-01 and stay in records_0101/). The wandb
#       packs stay out (v2): they are compressed, so no scan can see inside them, and they are separate files in
#       wandb_offline/ (the 01-02 pack is scanned when pack_wandb_0102.sh builds it).
#   records_0102/files_records.txt: the file list; MANIFEST.txt: files and bytes per top folder; SHA256SUMS: the
#   archive; scan.txt: the record files that contain a token-like string (ghp_, hf_ followed by 30 or more characters,
#   sk- followed by 20 or more, an _xsrf= value of 16 or more characters, a ?token= or &token= of 20 or more hex
#   digits), by name only, never the matches; they are left out. v2 (17:25, before any use; red team
#   rt_check_0102_endrun I1, M1): binary files are scanned too (grep -a), and the _xsrf= alternative needs a value,
#   so that a file that only mentions the pattern (decisions.md, the packers themselves) is not left out. v3 (17:35,
#   before any use; recheck r2, r4): a failed grep (status above 1) refuses instead of counting as clean, and the
#   JSON form "_xsrf": "value" is caught too.
# Its log must go outside every folder it reads (a log inside lm05b_agents/ would change while tar reads it):
#   cd /root/autodl-tmp/lm05b_agents/abl_0102 && nice -n 19 ionice -c3 bash pack_records_0102.sh > /root/autodl-tmp/pack_records_0102.log 2>&1
#   mv /root/autodl-tmp/pack_records_0102.log /root/autodl-tmp/records_0102/
set -euo pipefail
R=${PACK_ROOT:-/root/autodl-tmp}
OUT=$R/records_0102
if [ -e "$OUT" ]; then echo "refused: $OUT exists"; exit 2; fi
free=$(df -B1 --output=avail "$R" | tail -1 | tr -d ' ')
if [ "$free" -lt $((3 * 1024 * 1024 * 1024)) ]; then echo "refused: $free B free, less than 3 GiB"; exit 2; fi
mkdir -p "$OUT"
cd "$R"
{
  find lm05b_agents -type f ! -name 'ms_upload_1605.log' ! -path '*/__pycache__/*' ! -path 'lm05b_agents/abl_0101/tree_mod/*'
  find logs -type f
  find runs -mindepth 2 -maxdepth 2 -type f \( -name metrics.jsonl -o -name config.json -o -name DONE -o -name wandb_run_id.txt \)
  find eval -type f ! -name 'samples_*'
} | LC_ALL=C sort > "$OUT/files_records.txt"
# files with a token-like string stay out of the archive; only their names are written (scan.txt)
PAT='ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|_xsrf=[0-9A-Za-z|%:._-]{16,}|_xsrf" *: *"[0-9A-Za-z|%:._-]{16,}|[?&]token=[0-9a-f]{20,}'
set +e
tr '\n' '\0' < "$OUT/files_records.txt" | xargs -0 sh -c 'grep -laE "$0" "$@"; s=$?; [ "$s" -le 1 ] || exit 255; exit "$s"' "$PAT" > "$OUT/scan.tmp"
st=$?
set -e
if [ "$st" -ne 0 ] && [ "$st" -ne 123 ]; then echo "refused: the scan failed (xargs status $st)"; exit 2; fi
LC_ALL=C sort "$OUT/scan.tmp" > "$OUT/scan.txt" && rm -f "$OUT/scan.tmp"
if [ -s "$OUT/scan.txt" ]; then
  LC_ALL=C comm -23 "$OUT/files_records.txt" "$OUT/scan.txt" > "$OUT/files_records.tmp" && mv "$OUT/files_records.tmp" "$OUT/files_records.txt"
fi
echo "[pack] $(date '+%F %T') $(wc -l < "$OUT/files_records.txt") record files; $(wc -l < "$OUT/scan.txt") left out by the scan"
tar czf "$OUT/lm05b_records_0102.tar.gz" -T "$OUT/files_records.txt"
( cd "$OUT" && sha256sum lm05b_records_0102.tar.gz > SHA256SUMS )
{
  echo "== files_records.txt"
  tr '\n' '\0' < "$OUT/files_records.txt" | xargs -0 stat -c '%s	%n' | awk -F '\t' '{split($2, p, "/"); k = p[1] "/" p[2]; n[k]++; b[k] += $1} END {for (k in n) printf "%8d files %14d B  %s\n", n[k], b[k], k}' | LC_ALL=C sort -k5
} > "$OUT/MANIFEST.txt"
ls -l "$OUT" | awk 'NR > 1 {print $5, $9}'
cat "$OUT/SHA256SUMS"
