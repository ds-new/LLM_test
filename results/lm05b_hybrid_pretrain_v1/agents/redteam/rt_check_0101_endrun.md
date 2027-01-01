# Red team check 2027-01-01 18:55: wandb pack, end-of-run sequence, interim reading

Standing red team, task rt0101, prefix `rt0101_`. Start 18:52:25 +08, end 18:57:56 +08.

How this was done:
- Container files under /home/claude/loop0101/ were read only.
- The instance was read by GET through `getn` (cache no-store) only. 9 reads at 18:54:12–18:55, listed at the end. No writes, no terminal, no sh2/put/getf/sh3, and no globals but `rt0101_*`.
- The arithmetic in section 3 ran in a Claude Science cell on the linked computer (run_vbp7hs9mc3b409jnw806225f1k), on values copied from the partial JSON.

## Counts

**0 blocking, 2 important, 7 minor.** Nothing needs to stop. The end-of-run sequence can run as drafted once I1 and the wording in I2 are settled.

## Important

**I1. E7 should wait for a yes, like the records archive in E11.**
- The user's messages today (15:45, 15:53) ask for the loop ablation, the generation test, the report and the shutdown. They say nothing of a download.
- The standing wish about wandb packs (a tar.gz in ~/Downloads) says how they like packs delivered. It is not a yes for this download in this chat. A download to their computer is an act they approve each time, and a save dialog is no substitute: they may not be at the Mac when it appears, and a dialog left open or cancelled loses the file (recheck section 6).
- Fix: ask once now, in one line, for both files, with names and sizes:
  - lm05b-ablations-0101_wandb.tar.gz, a few MB, with the sync line;
  - lm05b_records_0101.tar.gz, tens of MB; the 17:05 question is still open.
- Download only what they say yes to. Without an answer by the shutdown, leave both on the data disk, and say in the final reply where they are and that the data disk is kept only for a limited time after a shutdown.

**I2. The gate sentence overstates the rise after step 6000.**
- The values in the partial JSON (b114a83688939f1a, gates of t0101_l2_mid4x2, channel mean) are:

  | Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 | 7630 |
  |---|---|---|---|---|---|---|---|---|
  | Mean | 0.1048 | 0.1903 | 0.2704 | 0.3467 | 0.4214 | 0.4969 | 0.5299 | 0.5324 |

- The rise per 1000 steps is 0.0855, 0.0801, 0.0763, 0.0747 and 0.0755 up to step 6000 (0.078 on average). It is then 0.033 from 6000 to 7000, and 0.004 per 1000 from 7000 to 7630.
- The cooldown starts at step 6104 (decay_fraction 0.2 of 7630: 1526 decay steps, train.py lines 110–111).
- So "rising about 0.08 per 1000 steps to 0.530 at 7000" is wrong for the last stretch. "Still rising when the cooldown starts" is true: there was no slowing up to 6000.
- The values at 7630 are right: 0.532 (min 0.054, max 0.928).
- Suggested text: "The gate rises almost linearly, by 0.075–0.086 per 1000 steps, from 0.105 at step 1000 to 0.497 at step 6000, with no slowing before the cooldown starts at step 6104; in the cooldown it levels off (0.530 at 7000, 0.532 at 7630; min 0.054, max 0.928)." In Chinese, for the report: "门从第 1000 步的 0.105 几乎线性地涨到第 6000 步的 0.497（每 1000 步涨 0.075–0.086），到冷却开始（第 6104 步）时还没有放慢；冷却期间趋平（第 7000 步 0.530，第 7630 步 0.532；最小 0.054，最大 0.928）。"
- Whether it would have kept rising with a longer stable phase is not known, so say nothing about it.

## Minor

**m1. E8: the stated reason is not quite right, but the placement is.**
- With the log inside records/, the packer writes to it only before tar (line 39) and after it (lines 47–48). GNU tar with `czf` writes nothing on success. So the log would not change while tar reads it, and would not cause the exit 1 by itself.
- It would change only if tar printed a warning, and then tar exits 1 anyway.
- Keeping the log outside is still right. Otherwise the archive would hold a cut copy of its own log, ending at the "[pack] … record files" line.
- The real exposure is any other file that changes during tar: GNU tar exits 1 on "file changed as we read it", and set -e then stops before SHA256SUMS.
- Fix: just before E8, in terminal 3:
  - `pgrep -af 'watch_switch|gen_0101|abl_0101|pack_wandb|run_train|lm05b.train'` should show nothing;
  - `find lm05b_agents logs runs eval wandb_offline -type f -newermt '-2 min'` should list nothing.
  - Do E1's and G1's GPU readings before E8, and save no file open in JupyterLab's editor under those folders during E8 (a save writes .ipynb_checkpoints there).

**m2. E8 question b: nothing else should be writing, if the order holds.**
- The watchdog is not running: status.json still shows 2026-12-31 19:32:40 (GET 18:54:12).
- wandb_pack_loop.sh has not run since the reboot: the three packs are from 12-31 17:01–19:29.
- The workers, the watcher (exits by itself within 10 s of l1's DONE, or E2), gen (E5), E3, E4 and E6 all end before E8.
- The runs' wandb folders and checkpoints are not in the file list.
- I cannot see processes by GET, so the m1 check is the proof.

**m3. E4 question c: yes, exactly the six runs, with three caveats.**
- summarize_runs.py (8c4c76d076d6eb71 on the instance, GET 18:54:14) globs `--runs` + `--prefix` + `*`. The prefix defaults to "", so it takes `$T/*`: the six symlinks, sorted.
  - It reads `<link>/metrics.jsonl` through each link, names each run by its link name, and finds both seeds.
  - Its reference (seed mean), gap (max − min) and threshold (max(k·gap, floor)) are the same formulas as analyze_abl_0101.py.
- The caveats:
  1. It gives only per-run deltas against the reference. So b, c, s1 and s2 can be compared with E3 directly; a, d, s3 and s4 only as differences of its deltas, or not at all (a8 is not among the six).
  2. Its words are better / worse, where analyze says lower / higher.
  3. In a shell without set -e, a failed mktemp leaves T empty, and the ln lines would make links in "/". Write `T=$(mktemp -d -p /root/autodl-tmp g1_0101.XXXXXX) && [ -d "$T" ] && for r in …; do …; done`, and cleaning up only `[ -d "$T" ] &&`.

**m4. The 61% is one of two readings and carries single-seed spread.**
- l2 − reference / l3 − reference = 0.0149 / 0.0245 = 0.609.
- Against the seed-1234 near-null t1231_a8_zloss it is 0.0140 / 0.0236 = 0.594.
- With each run off by one per-run seed SD (0.0008 = gap / √2) it spans 0.56 to 0.66.
- Say "about 60% (59–61% by the two references; one seed per run)". Per domain the share is math 0.91, zh_web 0.58, wiki 0.59, code 0.47 and en_web 0.44. That is the same math observation as in 3c and needs the same "suggestive" label if quoted.

**m5. "Clearly" in (a) needs its basis.** +0.0096 is 2.9 × the 0.0033 threshold and 8.7 × the seed gap. Write "clearly by the registered rule (one seed per arm)". Nothing beyond the rule supports it.

**m6. pack_wandb_0101.sh is right, with two small gaps.**
- If a run has no wandb/ folder, `find` fails inside `n=$(…)` and set -e ends the script without a "refused" line. Add `[ -d "$R/runs/$r/wandb" ] || { echo "refused: $r has no wandb folder"; exit 2; }`.
- It is not on the instance yet (GET 18:54:13: 404). Put it there and hash-check it (565156c57b03cc80) before E6.
- The rest is right:
  - it refuses an existing pack, a missing DONE, and anything but one offline run per run;
  - its stage folder is on the data disk and removed by the trap;
  - the top-level folder is wandb/;
  - the sync line uses offline-run-20270101_*.

**m7. After `shutdown`, cancel any scheduled checks or reminders for this instance.** The user's standing wish is that scheduled checks stop as soon as the machine is shut down or unreachable. Also cosmetic: the partial MD prints "0" tokens/s for runs with no record past step 1000; print "–".

## 3. The interim reading: records/abl_0101_results_partial_1846.md (aabc8578ce7d71f6) and .json (b114a83688939f1a)

I checked every number against the JSON, recomputed in the cell named above.

| Claim | Check | Verdict |
|---|---|---|
| a) l2 − l3 = +0.0096, about 3 × 0.0033 | +0.0096 (1.19901 − 1.18942), 2.89 × the threshold (0.003324), 8.7 × the seed gap (0.001108) | Right. The word "clearly": m5 |
| b) l2 − reference = −0.0149 at 1.30 × FLOPs; about 61% of s1 −0.0245 | −0.0149 and −0.0245; 0.609; 1.2994 × FLOPs (check_abl_0101.json) | Right as arithmetic; give the second reference and the spread (m4) |
| Math: l2 − l3 = +0.0023, inside seed noise (the seeds differ 0.0024 on math) | +0.0023; seed gap on math 0.0024 (1.12893 against 1.12649) | Right |
| +0.011 to +0.012 on the other four domains | en_web +0.0121, zh_web +0.0108, code +0.0113, wiki +0.0115 | Right (0.0108 rounds to 0.011) |
| "Suggestive only (one seed)" | The other domains' seed gaps are 0.0013–0.0030, so their +0.011–0.012 are 4–9 × their own gaps. The math contrast is real in this one run, but rests on one seed and on a per-domain noise estimate from a single pair of seeds | The right label. Keep it, and add no claim that looping helps math |
| Gate 0.105 at 1000 → 0.530 at 7000 → 0.532 at 7630, min 0.054, max 0.928 | All values right | But "about 0.08 per 1000 steps to 7000" is not (I2) |

Nothing else in the reading goes beyond one seed. l1 and l0, with comparisons c, d, s2 and s4, were unfinished at 18:46, and the reading rightly leaves them out.

Throughput: l2's median is 155,540 tok/s against l3's 151,749 (2.5% faster at the same FLOPs), against the base seeds' 204,664. If quoted, say it is a single run each, measured alongside the other GPU's run.

## Reads (instance, GET through getn, cache no-store)

| Time | Path (under /root) | Result |
|---|---|---|
| 18:54:12 | autodl-tmp/lm05b_agents/status.json | time 2026-12-31 19:32:40 (watchdog not running) |
| 18:54:13 | autodl-tmp/lm05b_agents/abl_0101/records/abl_0101_results_partial_1846.md | aabc8578ce7d71f6 |
| 18:54:13 | …/records/abl_0101_results_partial_1846.json | b114a83688939f1a |
| 18:54:13 | …/abl_0101/pack_wandb_0101.sh | 404 (not yet on the instance) |
| 18:54:13 | …/abl_0101/pack_records_0101.sh | c26544e5337d3766 (same as the container) |
| 18:54:13 | …/abl_0101/analyze_abl_0101.py | 2108cbb65f690918 (same as the container) |
| 18:54:14 | autodl-tmp/lm05b/lm05b/tools/summarize_runs.py | 8c4c76d076d6eb71 (as expected) |
| 18:54:14 | …/records/abl_0101_results_partial_1846.md | text re-read for the table |
| 18:55 | …/records/abl_0101_results_partial_1846.json | text re-read for the values |

That is 9 GETs, and 69 today. None wrote anything.
