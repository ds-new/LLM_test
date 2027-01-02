# Red team recheck 2027-01-02: fixes for rt_check_0102_endrun (798dc9e78102e5ba)

Start 17:23:27 +08, end 17:26:44 +08.

## Reads and runs

**Container files read, 17:23–17:26.** I did not touch the instance.
- endrun_0102.md 3125f80d3d55248c.
- pack_wandb_0102.sh 9ac770c7192ecb65.
- pack_records_0102.sh 0867463c9a098fcc.
- fake_tree_test.sh 85f9289754015fa3 and its output 0e6ef00d7439b505.
- cmp_g1_0102.py 9882adf0ec029099, its test 03a94806044a5409 and output fdc770d6d5a1f0d8.
- routing_0102.py ad28b7d70ac2fcc9.
- speed_after_0102.py 594bbd63a971bed9.
- The *_v1_before_rt.* files, diffed against these.
- /home/claude/sync/s2240/scan_pkg.sh 38bee6677d1c2fee (named by E8b).

**Runs, all under /tmp. Nothing under /home/claude was changed.**
- fake_tree_test.sh on copies in /tmp/rtft. Every line matches the recorded output with times, paths and hashes masked; the gzip sizes differ by 2 B, from the embedded timestamps.
- The narrowed `_xsrf=` alternative against eight strings, with grep -E.
- speed_after_0102.py on a copy with RUNS pointed at /tmp/rtspeed. DONE was written as a naive UTC+8 time, and the script was read with TZ=Asia/Shanghai and with TZ=UTC.

## Counts

**0 blocking, 1 important, 4 minor.**

All 8 points of rt_check_0102_endrun landed and work. The important item is what remains of I1: older archives that would leave the instance unscanned if the user says yes to them.

## Important

**R1. E9 and E11 offer archives for download that no scan of the new standard has seen. This is the rest of I1.**
- **lm05b_records_0101.tar.gz:** built by pack_records_0101.sh with `grep -lEI` (text files only). It holds the compressed wandb_offline/*.tar.gz packs of 12-31 and 01-01 unscanned.
- **lm05b_eval_samples_0101.tar.gz:** pack_records_0101.sh:35 scanned only files_records.txt, never files_samples.txt, so the 146 MB of lm-eval per-item samples were not scanned at all.
- **wandb_offline/lm05b-ablations-0101_wandb.tar.gz and the 12-31 packs:** never scanned.
- Nothing is downloaded without a yes. But a yes to "the 01-01 archives" would send them out unscanned, against the standing rule.
- **Fix: a step before any such download**, on the instance. For each archive the user says yes to:
  - extract it into a temp folder on the data disk;
  - run `grep -rlaE "$PAT"` with the packers' pattern;
  - write the hits, names only, beside the archive;
  - remove only that temp folder.
- Any hit stops the download until the names are looked at. Expect false positives in the eval samples, which contain dataset text and generations, and judge them by name and context, never by quoting a match.
- Apply the same to the kept gdn2 and kda checkpoints if the user ever asks for them. `grep -a` covers their pickled metadata.

## Minor

- **r1. speed_after_0102.py:14–15 depends on the reader's time zone.**
  - The script parses DONE's naive `date +%FT%T` text as the reader's local time and compares it with the records' time.time().
  - My test, with DONE written in UTC+8 and dense3 ending 10 minutes before the last records:
    - read with TZ=Asia/Shanghai: 60 records after it, median 146,000 (right);
    - read with TZ=UTC: "no t0102_moe training records after it".
  - The opposite mismatch (written in UTC, read in UTC+8) would silently take every record.
  - On the instance both sides very likely share /etc/localtime: the worker's `date` printed 16:12:26 for the 16:12:33 launch. Still, use `t_done = os.path.getmtime(DONE)`, which the same `date … > DONE` writes. Print both, and refuse if they differ by more than 60 s.
- **r2. Both packers hide scan errors.**
  - pack_wandb_0102.sh:36 has `( … grep -rlaE … || true )`, and pack_records_0102.sh:36 has `2> /dev/null … || true`.
  - grep's 2 (an unreadable file) or xargs' 123 therefore count as clean. tar would probably fail on the same file, so the risk is small.
  - Fix: keep grep's status and refuse on a status above 1. For example: `rc=0; ( cd "$STAGE" && grep -rlaE "$PAT" wandb ) > "$SCAN.tmp" || rc=$?; [ "$rc" -le 1 ] || { echo "refused: scan error rc=$rc"; exit 2; }`. For xargs, refuse on a status other than 0 or 123 only when the grep stderr was non-empty.
- **r3. M4's tokens/s series is not addressed.** It was needed only if figure 11 shows throughput. E8 lists no series. Either state that figure 11 has no throughput panel, or bring a compact every-100-steps series of the six runs before the shutdown.
- **r4. An optional broadening.** `"_xsrf": "2|…"` (JSON form, with no `=`) is caught by neither the old nor the new pattern. This gap predates the change. If wanted, add `"_xsrf" *: *"[0-9A-Za-z|%:._-]{16,}` to both packers.

## The changes, checked

| Item | Where | Verdict |
|---|---|---|
| I1, wandb pack | pack_wandb_0102.sh:34–38 | The staged folders are scanned with `grep -rlaE` (binary too) before the tar. Any hit refuses with names only; the stage is removed by the trap and no pack is left. Confirmed by the fake test's binary-token case. |
| I1, records | pack_records_0102.sh:27–34 (the file list, now without wandb_offline) and :36 (the scan) | `-laE` (binary too); the compressed wandb packs are left out; the fake test's binary file with a token is left out. |
| M1, the narrowing | both packers | **No objection.** `_xsrf=[0-9A-Za-z\|%:._-]{16,}` still catches a raw Tornado/Jupyter value (`2\|mask\|token\|timestamp`), its URL-encoded form (`%7C`) and a bare hex value. It skips "contains _xsrf=)", "`_xsrf=`" and the packers' own pattern text. It would miss a value under 16 characters, but real ones are about 60, and the Jupyter token itself is caught by `[?&]token=`. decisions.md and both packers are now kept (fake test: 3 of 3 in the archive), and scan.txt should be empty (E7). |
| M2 | speed_after_0102.py; E3 and E8 | Saved to records/moe_speed_after_dense3_0102.txt, with the count and both slopes' time-adjusted m1 (formula as the analysis). For the time base, see r1. |
| M3 | cmp_g1_0102.py; E4 | It reads the md's reference line and the csv's delta and d_* columns, and compares all eight runs (seeds included). It fails on a run missing from either side or on two different references. The 5.1e-5 tolerance is right for 4-decimal values, the test shows a 2e-4 move fails, and it uses no better/worse wording. |
| M4 | routing_0102.py; E2 and E8 | One JSON entry per pass and layer, with the moe_ prefix dropped and no key clash. The gpu_readings files are in E8. For the series, see r3. |
| M5 | E11 | Lists the data-disk-only items and the retention caveat. |
| M6 | E8b | scan_pkg.sh (38bee6677d1c2fee) covers host identifiers, _xsrf, ghp_, sk- and hf_. Run it from the folder holding the copies, since it scans ".". |
| M7 | E10 | The shutdown is worded in the future tense, with the checks cancelled after it. |

**Runbook order:** as before, complete. Add R1's scan before any yes-download of the 01-01 or older archives.
