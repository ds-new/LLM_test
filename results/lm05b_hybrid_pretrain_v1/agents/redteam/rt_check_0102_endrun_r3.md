# Red team third look 2027-01-02: changes since rt_check_0102_endrun_recheck (0547069c51f14342)

Start 17:29:14 +08, end 17:31:05 +08.

## Reads and runs

**Container files only; I did not touch the instance.**
- Read, with the stated hashes:
  - scan_archive_0102.sh 6860b03da7673662;
  - scan_archive_test_out.txt 908a50e42352b427;
  - speed_after_0102.py a77e467ae774a73b;
  - pack_wandb_0102.sh eb082fd442177f37;
  - pack_records_0102.sh 2202a9da8ce85d1d;
  - fake_tree_test_out.txt 59c9b7ffa9875a0f;
  - endrun_0102.md 1bc15097e6f0af3e.
- The three scripts were diffed against their *_v*.bak versions.

**Runs**
- I tested the records packer's new grep wrapper (`xargs -0 sh -c 'grep …; s=$?; [ "$s" -le 1 ] || exit 255; exit "$s"'`) in /tmp/rtxw.kxPeR7:
  - a clean file: xargs status 123, accepted;
  - a missing file: grep 2, then 255, xargs 124, refused.
- I did **not** rerun fake_tree_test.sh for v3. A built-in safety check stopped my command, which ran that test (it removes its own temp tree) together with removals of my own scratch folders, and I did not retry it.
  - My scratch folders under /tmp stay: rt0102, rtmoe, rtmoe2, rtmoe3, rtspeed, rtft, rtxw.kxPeR7, all small and container-only. Nothing under /home/claude was written except this report.

## Counts

**0 blocking, 0 important, 1 minor.** All five recheck points landed.

## Minor

**n1. scan_archive_0102.sh: the inner-archive loop should list its inputs first.**
- The loop reads `find` through a process substitution while it extracts into `"$f.d"` beside each inner archive.
- With find's usual whole-directory reads it stays at one level. Listing the inner archives before extracting any makes "one level" certain: `find "$TMP/x" -type f -name '*.tar.gz' -print0 > "$TMP/inner.list"`, then read the list.

## Checked

| Point | Where | Verdict |
|---|---|---|
| R1 | scan_archive_0102.sh; E6b | The archive must be in records_0101/, records_0102/ or wandb_offline/ (readlink -f). It refuses an existing scan file, and space under 12× the archive + 1 GiB. It extracts without owner or permissions, opens one level of inner *.tar.gz, runs `grep -rlaE` with status > 1 refused, writes names only, and the trap removes the temp folder. The test covers a token in a binary file inside an inner wandb pack, the JSON cookie form in a samples file, a clean pass, both refusals and no temp left. E6b runs it on all seven archives that may go to the Mac, after E6, with its log copied in E8. For the 146 MB samples archive, the space check asks for about 2.8 GB. |
| r1 | speed_after_0102.py:17–22 | dense3's end is taken from the DONE file's mtime; the script refuses if the text, read as local time, differs by more than 60 s. |
| r2 | pack_wandb_0102.sh:38–43; pack_records_0102.sh:38–44 | A grep status above 1 refuses (verified above for the records packer), stderr is no longer thrown away, and the temp list stays out of the tar. |
| r3 | E8 | Figure 11 has no throughput panel; the medians come from the results JSON. |
| r4 | all three scanners | The JSON form `"_xsrf" *: *"…{16,}"` is added next to the cookie form. |
