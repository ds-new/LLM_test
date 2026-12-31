# rt_check_1140: red-team review of analyze_abl_1231.py v2 and the 11:40 amendment

**Reviewer:** standing red team, independent subagent. Written 2026-12-31, about 11:45 +08.

**Items reviewed:**
- `analyze_abl_1231.py` v2 (sha16 d5cba56483ce7955), against v1 (`analyze_abl_1231_v1.py`, 27bebe3e3b50a9a6), `summarize_runs.py` and `dec_1140_add.md` (d78d280b49ba889b).

Blocking keeps the coordinator's meaning: a running or queued run must be stopped.

**Method:**
- **Instance reads.** 3 GETs through `getn`, cache no-store, 11:39:29–11:39:30 +08, all HTTP 200 (listed at the end). No instance writes, no terminal, no `sh2` or `put`; `JT`/`getn`/`sh2`/`put` untouched; all REPL names start with `rt1110_`. The decisions.md line numbers for summarize_runs.py refer to the copy read at 10:55, which is unchanged in size.
- **Hashes:**
  - Instance `decisions.md` is 02ac530bfb306c7b (388,093 B). Its tail from byte 385,356 (2,737 B) is d78d280b49ba889b, which equals `dec_1140_add.md`.
  - The poller on the instance is f99c7eef253fa02c, as registered. Its log has one line: "start … 11:35:06; script f99c7eef253fa02c".
- **Container tests** (my own, in /tmp):
  - (d) v2 on 8 synthetic eight-run sets against my transcription of summarize_runs.py lines 22–84, now including its `d_<domain>` deltas: final step and `--last 3`.
  - (e) the refusals: a missing domain, a variant ending at step 7500, a variant without DONE, an existing output, a seed without DONE; each with and without `--partial`.
  - (f) v1 against v2 on the same data.

**Result: blocking 0, important 0, minor 6 (7 with the addendum at the end).** v2 can be used as registered; the two Markdown gaps (m1, m2) are worth fixing first, and both are a few lines.

## Agreement with summarize_runs.py (the registered G1 command)

The G1 values are unchanged from v1 and still agree exactly:
- **Reference:** (s1 + s2)/2 (line 160), against summarize_runs's sum/len (summarize_runs.py 64).
- **Gap:** |s1 − s2| (line 161), against max − min (66).
- **Threshold:** max(3·gap, 0.003) (line 162), against 67.
- **Delta and classes:** the same strict inequalities (lines 118–123), against 69–82.

On test (d), every reference, gap, threshold, delta and class matched bit for bit in all 8 sets, for both the final step and last-3. So did every per-domain delta, at the final step and for last-3 (largest difference 0.0), against summarize_runs's `d_<domain>`.

Test (f) gave the same G1 values, the same registered log-Z level and the same largest rise in v1 and v2. The manipulation check gives the same boolean as v1's "steadier".

The designed difference remains: v2 requires DONE and a matching final step (lines 146–154, 175–180), so it refuses where summarize_runs would print "unfinished". The A1 note in the docstring (lines 6–7) says it is reported beside the registered table.

## The revision items

- **D1: correct.**
  - **Stable-phase rise:** `stable_rise` uses the registered 10-record trailing mean and ≤ 200-step windows, restricted to steps 1000–6100 (lines 66–77, 90). The step-6100 record covers steps 6091–6100, and the cooldown starts at step 6104 (lr_scale, build.py 111–116; decay_start 6104).
  - **Cooldown climb:** `cooldown_climb` is the final logged train/logz minus the 10-record mean ending at step 6100 (lines 88, 91), exactly as dec_1140 line 2 words it.
  - **Manipulation check:** it keeps the registered statistics, with both below the smaller seed value (lines 188–201).
  - **Reporting:** all four log-Z numbers are reported for every run, in the JSON rows and the Markdown table (lines 225–243).
- **A2: correct.** Per-domain last-3 deltas against the seeds' last-3 per-domain means (lines 167–168, 186–187). These are identical to summarize_runs `--last 3` in test (d).
- **A3: correct.** The reproducibility check records both final steps and flags any mismatch (lines 210–213).
- **A4: correct.** A missing domain at a final evaluation stops with exit 2 before any output is written (lines 100–103; test (e)), with or without `--partial`, as the docstring says.
- **A5: correct.** A variant ending at another step is refused (exit 2) unless `--partial`; with `--partial` it is listed with the reason (lines 175–180; test (e): "t1231_a6_xsa ends at step 7500, the seeds at 7630").
  - A variant without DONE is refused, or listed with `--partial`.
  - A seed without DONE is refused even with `--partial`.
  - An existing output file is refused.
- **A6: only partly done.** See m1.

## Minor

- **m1. The CPU-job text is missing from the Markdown file.** `--cpu-jobs` is copied into the JSON (line 217) and printed to stdout (lines 247–249). The Markdown file, however, is written (lines 244–246) before the text is appended to `lines` (247–248). As a result `records/abl_1231_support.md` lacks it: in test (d) it appeared 0 times in the .md and once in stdout, in all 8 sets. The 11:25 I2 wording asks for the throughput to be "reported with the windows of any CPU job". Fix: move lines 247–248 above line 244.
- **m2. The manipulation-check result is not in the Markdown.** `manipulation_check_holds` (line 200) appears only in the JSON. The Markdown has the four log-Z columns but no line saying whether the check held for t1231_a8_zloss and t1231_a8_zloss_1e-4. Add one line per z-loss run.
- **m3. The cooldown climb mixes a single record with a 10-record mean.** It subtracts a 10-record mean (ending at step 6100) from one record (`pts[-1]`, line 91), so its noise is dominated by that one 10-step record. This matches dec_1140's wording, so it is consistent. A symmetric version would use the 10-record mean ending at the final step. Changing it would need the text changed before results, and it is descriptive only.
- **m4. Last-3 arithmetic differs from summarize_runs in the last bit.** The last-3 means use `statistics.fmean`, which sums with `math.fsum` (lines 106–109). summarize_runs uses a left-to-right sum (summarize_runs.py 49–50). The two can differ in the last bit, which could change a last-3 class only at an exact tie. They were identical in all 8 sets of test (d). The final-step G1 values use the same arithmetic as summarize_runs and are exact.
- **m5. dec_1140 line 2 does not say what a failed manipulation check means.** For the 1e-5 run it can fail within the seeds' own log-Z spread: the 12-25 seed levels are 14.816 and 15.112, 0.30 apart (rt_check_1130 table). Suggested wording: "a failed check is reported and changes no decision".
- **m6. The 0.45–1.25 climb figures come from a different measure than the registered one.** "log Z climbs by 0.45–1.25" (dec_1140 line 2) comes from single records at steps 6100 and 7630 (the values in rt_check_1130's table). The registered cooldown climb uses the 10-record mean ending at 6100, so the script's values for comparable runs will differ slightly from these figures. Say which measure the range uses.

## Amendment accuracy

dec_1140_add.md states rt_check_1130 correctly:
- counts;
- the poller's tensors (2 values; 2 × 4 values; 16 norm weights);
- step 7000 as the last guaranteed read, with about 1.1% of the LR integral after it, and the 5–7 s window for step 7630;
- the cooldown windows of the registered rise, 6170–6720;
- the seed-1234 data-order caveat;
- D2–D4.

The move from "log-Z steadier" to a manipulation check, with the z-loss decision on BPB alone, is registered before any result is read.

## Reads

All reads were made through `getn` with cache no-store. Times are +08, taken when each GET was issued.

| Time | Format | Status | Characters | Path (relative to /root) |
|---|---|---|---:|---|
| 11:39:29 | base64 | 200 | 524269 | autodl-tmp/lm05b_agents/decisions.md |
| 11:39:30 | text | 200 | 156 | autodl-tmp/lm05b_agents/abl_1231/records/watch_switch_1231.log |
| 11:39:30 | base64 | 200 | 8722 | autodl-tmp/lm05b_agents/abl_1231/watch_switch_1231.py |

**Container reads, 11:37–11:39:** `analyze_abl_1231.py`, `analyze_abl_1231_v1.py` (with a diff between them) and `dec_1140_add.md`.

**Note on the terminal preview:** the browser tool's automatic preview at 11:39 showed a CPU-side scoring job in the terminal ("step28612: 201 documents … scoring 937s | peak RSS 4.60 GiB") and a second one starting ("25 / 201 documents, 95s"). This was not a getn read and is not verified. Its window belongs in `--cpu-jobs` (m1).

## Addendum (about 11:45): analyze_abl_1231.py v3 (2950f3708e28ebf3)

**Diff against v2.** The diff against the reviewed v2 (kept as `analyze_abl_1231_v2.py`, d5cba56483ce7955) touches only the Markdown block near the end. Nothing else changed: arguments, refusals, G1 arithmetic, log-Z statistics and the JSON are as reviewed above.
- **New lines.** The diff adds one line per z-loss run with the manipulation check. Each line reads "holds", "does not hold" or "not computed", followed by the run's level and largest rise and the smaller seed values.
- **Moved line.** The `--cpu-jobs` text now goes into `lines` before the .md is written (m1 and m2 fixed).

**Parsing.** The new expression is read as "not computed" if z is None, else ("holds"/"does not hold" + the f-string). Only the chosen branch is evaluated, so a missing run never reaches the format calls.

**Container tests** (my own copy, same hash):

| Case | Result |
|---|---|
| Complete set | rc 0; both z-loss lines "holds (level …, largest rise …; smaller seed values …)"; the CPU-job line is in the .md |
| a8_zloss absent, `--partial` | "not computed" for a8_zloss; the other run is reported |
| a8_zloss_1e-4 without DONE, `--partial` | "not computed" |
| A seed without train/logz | Both "not computed" (seed_level is None, line 194) |
| Empty `--cpu-jobs` | No CPU line |

**Minor (m7).** The new lines can still fail in one case. A z-loss run that is complete (DONE and a final evaluation) but has no level or largest rise raises `TypeError` at `{z['level']:.3f}`. That means fewer than 110 train/logz records, or none at all. The crash comes after the JSON is written (lines 220–222) and before the .md, so a rerun then refuses ("… .json exists") until the JSON is removed by hand. My test with a z-loss run stripped of train/logz reproduced this (rc 1).
- **It cannot occur in this queue:** train.py line 361 logs train/logz at every logged step, 764 records per run.
- **Fix if wanted:** a one-line guard formatting None as "n/a" would make the block total.

The decision to adopt m1 and m2 and to note m3 and m4 is consistent with the findings. Counts for this record are now blocking 0, important 0, minor 7.
