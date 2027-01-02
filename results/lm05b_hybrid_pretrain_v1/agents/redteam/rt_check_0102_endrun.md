# Red team check 2027-01-02: end-of-run steps and the two packers (rt_check_0102_endrun)

Start 17:14:46 +08, end 17:19:05 +08.

## Reads and runs

**Container files read, 17:14–17:19.** I did not touch the instance.
- endrun_0102.md 50428b841858349d.
- pack_wandb_0102.sh 8d853dbb314fdf1b.
- pack_records_0102.sh d9507bc50446a75a.
- fake_tree_test.sh 190de744eec48834 and its output 9ccf4b7f5a8dd188.
- For comparison, from the package:
  - agents/abl_0101/pack_wandb_0101.sh, pack_records_0101.sh and endrun_0101.md;
  - agents/redteam/rt_check_0101_endrun.md;
  - agents/decisions.md.
- The current decisions.md copy, /home/claude/gdn2_0102/dec/decisions.md, is 09d6d14621672680, the hash given for both sides.
- lm05b/tools/summarize_runs.py in the MoE repo is 8c4c76d076d6eb71.

**Runs:** the pack_records scan regex over container copies of files that are also on the instance. Nothing else was run, and nothing was written except this report.

## Counts

**0 blocking, 1 important, 7 minor.**

- The steps can run as drafted once I1 is added to pack_wandb_0102.sh, before it is uploaded.
- None of the 01-01 end-of-run findings is reintroduced.
- One new consequence of the 01-01 record itself shows up (M1).

## Important

**I1. The wandb pack is never scanned, although it leaves the instance. It goes to the user's Mac and then to wandb.ai with their yes (E9).**
- pack_wandb_0102.sh (lines 27–30) copies and tars the offline-run folders without looking at their contents. Those folders hold:
  - files/output.log (the training stdout);
  - files/wandb-metadata.json (program, arguments, host, git);
  - config.yaml;
  - the binary run-*.wandb log.
- pack_records_0102.sh:34 then scans only text files: `grep -I` skips binaries. So the new pack inside the records archive, and the older wandb_offline/*.tar.gz packs from 12-31 and 01-01, go out unscanned a second time.
- The practical risk is low: offline mode writes no API key into the run folder. But the standing rule is "scan anything that leaves the instance", and the runbook does not keep it here. I missed the same gap in pack_wandb_0101.sh on 01-01 (rt_check_0101_endrun m6 called "the rest right").
- **Fix, in pack_wandb_0102.sh between the copy loop (27–29) and the tar (30):**
  ```
  RX='ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|_xsrf=|[?&]token=[0-9a-f]{20,}'
  SCAN=$R/wandb_offline/lm05b-ablations-0102_wandb.scan.txt
  grep -rlaE "$RX" "$STAGE/wandb" | sed "s|^$STAGE/||" | LC_ALL=C sort > "$SCAN" || true
  if [ -s "$SCAN" ]; then echo "refused: token-like strings in $(wc -l < "$SCAN") file(s), names in $SCAN"; exit 2; fi
  ```
  - `-a` also searches the binary .wandb logs; it prints names only.
  - Add a case with a token-like string inside an offline run to fake_tree_test.sh.
  - For the older packs inside the records archive, either leave `wandb_offline/*.tar.gz` out of pack_records_0102.sh:31 (they stay as separate files on the data disk), or scan their members the same way after extracting to a temp folder. Say which in the final entry.

## Minor

- **M1. The scan will leave decisions.md out of the records archive.**
  - decisions.md line 374, the 01-01 entry that describes the scan's self-hit ("its pattern text contains _xsrf="), matches `_xsrf=`. I checked the current copy, 09d6d14621672680: 1 hit.
  - pack_records_0101.sh, its superseded v1 and pack_records_0102.sh also hit (2 hits each, their own pattern text), as on 01-01.
  - Nothing is lost, because hash-identical copies are in the container. But scan.txt will name decisions.md, which looks like a leak, and the archive's "all agent records" will not hold it. The fake test had no such file, so it did not show this.
  - Fix: in E7, grep each name in scan.txt against its container copy, which should be descriptive hits only, and say so in the final entry. Alternatively, narrow `_xsrf=` to a value, such as `_xsrf=2\|[0-9a-f]{8}`, in both packers.
- **M2. E3's result is only printed (endrun:29–30),** and E8's list (56–60) does not bring it to the container, though report section 16.2 needs it. Save it as records/moe_tps_after_dense3_0102.txt (the value, the record count and dense3's DONE time) before E6, and add it to E8.
- **M3. E4's cross-check should be kept, as a check and not a second analysis, and its comparison scripted.**
  - summarize_runs.py (8c4c76d076d6eb71) computes the same reference, gap (max − min), threshold and per-run delta from each run's final evaluation (lines 55–84).
  - Its eight-run output covers all six registered deltas against the reference:
    - c kda, d gdn_wide, s1 gdn2 and s5 base from abl_0102_results.json;
    - q1 moe and q2 dense3 from E2.
    So a mismatch would show.
  - "Must agree to 4 decimals" (endrun:40–41) is a comparison by eye, though. A few lines can read g1_0102.csv and the two JSONs and print the largest |difference| for the reference, gap, threshold and each of the six deltas; pass if all are below 5e-5.
  - In the record:
    - call it a descriptive check of the registered analysis, not registered for 01-02;
    - do not use its better/worse verdict words;
    - a mismatch is a bug to find before the final entry, not a second result.
- **M4. E8 (56–60) is missing three things the report or package may need after the shutdown.**
  - The gpu_readings/*0102* files, the df and compute-app readings that the entries cite (16:29, 17:10).
  - If figure 11 is to show throughput, a compact tokens/s series (every 100 steps) for the six runs. The results JSONs keep only the medians, and metrics.jsonl stays on the instance.
  - The E2 routing printout is fine, but its command is not written down. Give it as a one-liner or a small hash-checked script, so that moe_routing_0102.txt can be reproduced.
- **M5. The final reply and entry should list what exists only on the data disk (E9, E10):**
  - the wandb pack, the records archive, the two 01-01 archives;
  - the final gdn2 and kda checkpoints kept for the state-norm probe (about 0.8 GB each).
  - Also say that the data disk is kept only for a limited time after a shutdown (as on 01-01).
  - Each of these reaches the Mac only with the user's yes.
- **M6. E8's copies reach the container without a token scan** until scan_pkg.sh runs at package time. Run the same regex over them right after copying, names only. This is cheap, and it keeps the rule for them too.
- **M7. E10's final entry comes before `shutdown`.** Word the shutdown in the future tense ("the instance is shut down after this entry"), so the copy on each side stays true and hash-identical. Cancel the scheduled checks right after the shutdown, as E10 says; the user's standing wish is that they stop once the machine is off.

## The questions in the brief

**1. Does anything from the 01-01 end-of-run review come back?** No.
- **I1 (downloads only with a yes):** kept in E9 (61–63), for the wandb pack, the records archive and the 01-01 archives.
- **m1 (the log outside every folder it reads, and no writer during tar):** kept in E6. The log goes to /root/autodl-tmp and is then moved. The `pgrep` and `find -newermt '-2 min'` checks come before, with bracketed patterns for the training module (49–50). There are no editor saves during E6.
- **m3 (the mktemp guard):** kept in E4 (35, 39). Only the symlinks are removed (`find -type l -delete`) and then the empty folder.
- **m6 (the wandb-folder refusal):** kept at pack_wandb_0102.sh:19, and tested.
- **m7 (cancel the checks after the shutdown):** kept in E10.
- The fake test covers every refusal listed in E5 and E6, and the exclusions (0 matching members in the archive). It misses I1 and M1.

**2. Is E4 set up so that a mismatch would show?** Yes, see M3. It also belongs in the record as a descriptive check.

**3. Does the order E5 → E6 → E8 → E10 leave anything needed only on the instance?** Not once M2 and M4 are added.
- The figure curves and per-domain values are in the results JSONs (curves).
- The routing is in moe_routing_0102.txt. The small pre-launch records, pack logs, SHA256SUMS, MANIFEST and scan.txt are all in E8.
- The instance stays on until figure 11, section 16.2 and the final entry exist, so a missing record can still be fetched.
- Only the archives and the two kept checkpoints stay on the data disk (M5).
- Files written after E6 are the final decisions.md entry and the E8 transfers, and both exist in the container.

**4. Are the standing rules kept?**
- **Downloads only with a yes:** yes (E9).
- **Stop only our own processes:** yes. The runbook stops nothing; E1 and D1 only check that the workers ended by themselves.
- **No deletion of the user's data:** yes. E4 removes only its own symlinks and temp folder, and pack_wandb only its own stage folder, through a trap set after mktemp succeeded. The ckpt/ removals in D1 and E1 are the registered wrapper's, of these runs' own checkpoints.
- **Scan of anything that leaves the instance:** yes for the records archive's text files. Not yet for the wandb pack and the compressed members (I1), or for the E8 copies before packaging (M6).
