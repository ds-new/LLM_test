#!/usr/bin/env bash
# scan_archive_0102.sh ARCHIVE - scan an archive that may go to the user's Mac for a token-like string, before any
# download they say yes to (red team rt_check_0102_endrun_recheck R1: the 01-01 records archive was scanned as text
# only, with the compressed wandb packs inside it unscanned; the eval-samples archive and the wandb packs were never
# scanned). Extracts ARCHIVE into a temp folder on the data disk, and one level of inner *.tar.gz (the wandb packs
# inside a records archive) next to themselves, runs grep -rlaE (binary files too) with the packers' pattern (ghp_,
# hf_ followed by 30 or more characters, sk- followed by 20 or more, an _xsrf value of 16 or more characters in the
# cookie or JSON form, a ?token= or &token= of 20 or more hex digits), writes the matching file names only (never the
# matches) to ARCHIVE.scan.txt, and removes the temp folder. Reads ARCHIVE; writes only ARCHIVE.scan.txt and its temp
# folder. Refuses an archive outside records_0101/, records_0102/ and wandb_offline/, an existing scan file, less
# free space than about 12 times the archive plus 1 GiB, and a failed grep (status above 1). Any name in the scan file
# stops that download until the names are looked at (false positives are expected in the eval samples).
#   cd /root/autodl-tmp/lm05b_agents/abl_0102 && nice -n 19 ionice -c3 bash scan_archive_0102.sh /root/autodl-tmp/records_0101/lm05b_records_0101.tar.gz >> records/scan_archives_0102.log 2>&1
set -euo pipefail
R=${PACK_ROOT:-/root/autodl-tmp}
A=$(readlink -f "$1")
case "$A" in
  "$R"/records_0101/*.tar.gz|"$R"/records_0102/*.tar.gz|"$R"/wandb_offline/*.tar.gz) ;;
  *) echo "refused: $A is not an archive this script scans"; exit 2 ;;
esac
OUT="$A.scan.txt"
if [ -e "$OUT" ]; then echo "refused: $OUT exists"; exit 2; fi
free=$(df -B1 --output=avail "$R" | tail -1 | tr -d ' ')
need=$(( $(stat -c %s "$A") * 12 + 1024 * 1024 * 1024 ))
if [ "$free" -lt "$need" ]; then echo "refused: $free B free, need about $need"; exit 2; fi
TMP=$(mktemp -d -p "$R" scan_archive_0102.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/x"
tar xzf "$A" -C "$TMP/x" --no-same-owner --no-same-permissions
inner=0
find "$TMP/x" -type f -name '*.tar.gz' -print0 > "$TMP/inner.list"   # listed before any is opened (red team r3 n1)
while IFS= read -r -d '' f; do
  mkdir "$f.d" && tar xzf "$f" -C "$f.d" --no-same-owner --no-same-permissions
  inner=$((inner + 1))
done < "$TMP/inner.list"
PAT='ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|_xsrf=[0-9A-Za-z|%:._-]{16,}|_xsrf" *: *"[0-9A-Za-z|%:._-]{16,}|[?&]token=[0-9a-f]{20,}'
set +e
( cd "$TMP/x" && grep -rlaE "$PAT" . ) > "$TMP/scan.tmp"
st=$?
set -e
if [ "$st" -gt 1 ]; then echo "refused: the scan of $(basename "$A") failed (grep status $st)"; exit 2; fi
LC_ALL=C sort "$TMP/scan.tmp" > "$OUT"
echo "[scan] $(date '+%F %T') $(basename "$A") ($(stat -c %s "$A") B, sha256 $(sha256sum "$A" | cut -c1-16)): $(find "$TMP/x" -type f | wc -l) files scanned, $inner inner archives opened, $(wc -l < "$OUT") with a token-like string (names only in $(basename "$OUT"))"
