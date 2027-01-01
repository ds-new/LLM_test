# Red team re-check 2027-01-01 16:51: wrapper v3, specs v3, the running workers, gen_0101.py v2, decisions.md

Standing red team, task rt0101, prefix `rt0101_`. Items 1–3 cover blocking and important findings only; sections 4–6, the scripts you added, also list minors. Start 16:51:11 +08, end 16:58:18 +08.

Rules as before:
- Read only. The instance was read by GET through `getn` (cache no-store), 21 reads, listed at the end.
- No writes, no terminal input, no `sh2`, `put` or `getf`. My only globals are `rt0101_*`, in the script context.
- decisions.md is too big to hash in the page, so it was hashed in the script context with a plain SHA-256. That code reproduced lm05b_env.sh's known 6f860fc1272557b5 first.

## Counts

**0 blocking, 3 important, 6 minor**, including the two added scripts and the wandb plan (sections 4–6). Nothing running needs to stop.

## 1. abl_0101.sh v3, specs_0101.txt v3 and the running workers: no finding

- **The files are the same on both sides.** GET 16:51:40: abl_0101.sh 6762926e8c2b9dfc and specs_0101.txt 65479810966c530b. superseded/abl_0101_v2.sh is 090e3123fc53b8ca and superseded/specs_0101_v2.txt is 315bc9bb7eabbe3a.
- **The v3 change is what G-I1 needed.**
  - After `date +%FT%T > "$dir/DONE"` and before `rm -rf "$dir/ckpt"`, the l1_* and l2_* runs (matched on the spec name) call `CUDA_VISIBLE_DEVICES= nice -n 19 python -I "$HERE/watch_switch_0101.py" --once --runs "$run"`.
  - It writes to records/watch_switch_0101_final.log, and a failure only logs.
  - It uses the venv's python (lm05b_env.sh is sourced) and the watcher's write-once outputs.
- **Specs v3.** Dropping l1's `loop_start=0` leaves the same config, since 0 is the default. check_abl_0101.json (51de8c52b37d06b8, GET 16:52:16) reports 0 problems:
  - the pinned hashes equal the repo's (config 7723c7877cd9e18e, model 039967d280420bd3, flops 34fe0b6808953bdb; also read directly at 16:51:41);
  - l2 executes GGGA × 3 with the gates [1, 512], at 1.2994 × the base's FLOPs, the same as l3;
  - l1 executes GGGAGGGA at 1.0 × the FLOPs, with 19,464,624 fewer non-embedding parameters;
  - l0 runs at 0.7006 × the FLOPs;
  - the split is 2 + 2 over the GPUs.
- **The workers started with exactly the reviewed files.**
  - records/worker_gpu0.log (f23364c13add95e2) starts at 16:47:02 and records/worker_gpu1.log (af27f073b1582709) at 16:47:55.
  - Both log abl_0101.sh 6762926e8c2b9dfc, lm05b_env.sh 6f860fc1272557b5, specs 65479810966c530b, run_train.sh db5848c6c49c9d23, the three pinned hashes, and python /root/autodl-tmp/envs/lm05b/bin/python.
  - The train logs show "GDN backend fla" and attention "flash", and wandb offline, project lm05b-ablations (ids zsrrz6ua and n6ls17u3).
  - **l2:** 72.5M parameters (38.9M non-embedding), 0.65 GFLOPs/token, 158.1k tok/s and MFU 33.0% at step 10.
  - **l3:** 92.0M parameters (58.4M non-embedding), 0.65 GFLOPs/token, 154.9k tok/s and 32.4%.
- **The runs' configs match the 12-31 reference, apart from the intended fields.** I compared the run-dir config.json files field by field:
  - t1231_a0_base_s1 (239ef1b0970eaa84) against t0101_l3_dense12 (5e698e2e7bc7213b) differ only in run_name, seed (1 → 1234), n_layers (8 → 12), the four new loop keys at their defaults, and the derived parameter and FLOPs counts.
  - Against t0101_l2_mid4x2 (d50e2a5b44200521), the base differs only in run_name, seed, the loop keys (2, 6, 2, inject true), the 512 gate parameters and the FLOPs.
  - t1231_a8_zloss (4032895b5b3b406d) against l2 differs only in run_name, z_loss (1e-5 → 0), the loop keys, the gates and the FLOPs. So it is a fair same-seed near-null control, as the 16:50 entry uses it.
  - Train and data settings are identical: learning rate, schedule, batch, compile and ablation_mix.
- **The watcher.** records/watch_switch_0101.log (92dea667bd2631a0) started at 16:47:03 with script 02c2d1b0a30c1064, the two looped runs and the deadline 23:30.
- **Timing at these speeds.** l2 and l3 take about 1e9 / 156k ≈ 107 min plus evaluations, ending at about 18:40.
  - l0 then ends at about 19:45, matching your plan for gen. l1 ends at about 20:10, well inside the watcher's deadline.

## 2. gen_0101.py v2 (a9e81badfe5fba71, same on both sides, GET 16:51:41)

**Important R-I1. The new answer check still misreads correct answers, in two ways.** It runs at about 19:45, so there is time to fix it.

I ran the v2 `NUM` and `check_answer` unchanged on typical continuations:

| Continuation | Expected | v2 result |
|---|---|---|
| " 623." | 623 | False, no number found |
| " 14." | 14 | False, no number found |
| " The answer is 180.\n" | 180 | False, no number found |
| " Tom has 3 + 5 - 2 = 6 apples." | 6 | False, first number 3 |
| "\n2x = 8\nx = 4." | 4 | False, first number 2 |
| " 12 × 15 = 180。" | 180 | False, first number 12 |
| " 180 miles." | 180 | True |
| " x = 4" | 4 | True |
| " 1800" | 180 | False (correct) |

- **(a) A number followed by a full stop is never matched.** The lookahead `(?![\d.])` rejects the ".", and `(?:\.\d+)?` cannot take it without a digit. A sentence-final answer ("= 623.") is exactly what these prompts invite.
- **(b) "The first number must equal the answer" fails every worked answer.** The first number is then one of the question's own numbers (3, 2, 12).
- **Fix.**
  - Use `(?<!\d)(?<!\d\.)-?\d+(?:\.\d+)?(?!\d|\.\d)`, which allows a following full stop and still refuses a number inside "3.14".
  - Count a numeric answer as present if it occurs as a whole number in the first 100 characters, the same window the word rule already uses.
  - Record the first and the last number of that window beside it.
  - It stays a description, with the text next to it.
  - I tested this regex and rule on the 9 continuations above and on four traps: "x = 14" against 4, "in 2014" against 14, and "3.14" against 14 and against 3. All 13 come out right: every correct answer is found, and no trap matches.
  - The word rule (Paris, moon, as whole words in the first 100 characters, any case) is fine.
- **The rest of v2 is right.**
  - The card snippet is exactly as the card writes it. It loads a CPU copy (float32, trust_remote_code, use_kernels=False), with EOS first, `tok.encode(..., add_special_tokens=False)`, 64 new tokens, greedy and `use_cache=False`, decoded as out[0][1:].
  - Its shared prefix is taken against the first 64 tokens of the GPU greedy zh1 run. Greedy is prefix-consistent, so comparing 64 with 100 tokens is sound.
  - The --ref path is models/pythia-410m/main.
  - The notes on caches, the Chinese rows and 64 against 100 tokens are in.
- Also fix the header: it says "v2 (17:00, before any use)", but the file was written at 16:49 (container mtime 16:49:00, and the instance copy was already there at 16:51:41).

## 3. decisions.md (2f75bc30f2dd0c20 on both sides, GET 16:52:06)

**Important R-I2. Agree: append a correction, don't edit in place. But the correction must carry the evidence and three more fixes.**
- **Why append only.** Every earlier copy of the log has so far been a byte prefix of the next; decisions_before_2035.md is still a prefix of 2f75bc30f2dd0c20. That is what makes the log auditable.
  - The one edit in place, the 20:35 entry's counts (red team m3), happened before that entry was published anywhere. It is recorded in the entry itself, so it does not break this.
  - For 01-01 the entry is already on the instance, so append.
- **Why the correction matters.** The entry claims "registered before any run", but its header (16:50) is later than GPU 0's start at 16:47:02. As written, it reads as registered after the runs began.
- **The correction should state:**
  1. The entry was written at 16:46. Evidence: both container copies of decisions.md have mtime 2027-01-01 16:46:44, before the 16:47:02 start in records/worker_gpu0.log.
  2. "check_abl_0101.py f18bf4ee85fa4108 passed at 16:47" should read 16:45:29, the time you give for records/check_abl_0101.json.
  3. The generation test does not run "on GPU 1 before l3" as registered. It runs after l0, at about 19:45. So GPU 1's order is l3 → l0 → gen; the test is independent of the ablations, so the change is harmless.
  4. The final gen_0101.py hash, with the fixed answer rule, is registered before it runs. v2 already changes the check and adds the card snippet, both after the 16:46 registration.

## 4. analyze_abl_0101.py (2846d86832eaff12, container only), against the 16:50 entry: no blocking or important

- **The registered reading is implemented.**
  - G1 at step 7630 against the mean of t1231_a0_base_s1/s2, with the threshold max(3 × |s1 − s2|, 0.003) recomputed from the data.
  - (a) l2 − l3, (b) l2 − reference, (c) l1 − reference and (d) l1 − l0, in that order. Single-seed pairs use the same threshold.
  - l2 and l1 are also compared with t1231_a8_zloss (s3, s4), plus l3 and l0 against the reference as support.
  - Per-domain deltas, the last-3 mean, median tokens/s from step 1000, log Z and the gates per checkpoint and pass.
  - A comparison counts only when both runs are at step 7630 with DONE. The reference runs must be complete, and the outputs are opened with 'x'.
- **The key names match real data.** runs/t1231_a0_base_s1/metrics.jsonl (GET 16:57:24, 778,674 chars, DONE present) has 16 evaluations, the last at 7630.
  - The keys are val/mean_bpb and val/{en_web,zh_web,code,math,wiki}/bpb, with train/loss, train/logz and perf/tokens_per_sec.
  - The final mean is 1.2133895, as REPORT 13.6 gives 1.2134. These are the keys analyze_abl_1231.py used on 12-31.
- **Minor (m1–m3).**
  - m1. The registration says per-domain BPB is reported "math first", but DOMAINS lists en_web, zh_web, code, math, wiki. Put math first in the tables.
  - m2. The docstring says the comparisons are classed "mean and per domain". The code classes only the mean, which is right: 0.0033 is a seed gap of the mean, not of a domain. Fix the docstring.
  - m3. A missing domain is written as NaN into the JSON, which is not strict JSON. The 12-31 analysis also gave the last-3 classification (threshold 0.0041); adding one line for it would keep the two reports alike.

## 5. pack_records_0101.sh (fd568b1c6e5ca863, container only)

- **No blocking.**
  - It refuses if records_0101/ exists or less than 3 GiB is free.
  - It writes only under /root/autodl-tmp/records_0101/.
  - The `|| true` after the token scan keeps `set -euo pipefail` from stopping on "no match".
  - Files are left out by name only, and the matches are never written.
  - It packs run metadata without checkpoints or wandb folders. eval/ goes in without the samples, which get their own archive.

**Important R-I3. Keeping the records on the instance is acceptable as a plan only with two downloads before the shutdown.**
- **The bulk can stay on the instance,** and only the small 01-01 records that the report quotes need to reach GitHub:
  - verify_off_0101b.json, check_abl_0101.json, the worker and watcher logs, gate_*.json, abl_0101_results.json/md, gen_0101.json/md and the card line.
  - Those must be pulled into the container before the shutdown. gen_0101.json can exceed 50,000 characters, so pull it in chunks.
- **But records_0101/ would be the only copy** of the instance-only records the user asked on 12-31 to have uploaded ("所有记录性文件").
  - A shutdown keeps the data disk for a limited time only. AutoDL's documentation, as I know it, releases an instance that stays shut down for about 15 days, and its disks with it. Check the current rule.
  - So: download lm05b_records_0101.tar.gz to ~/Downloads through the built-in browser before the shutdown. It should be tens of MB. The samples archive, about 256 MB raw, is optional.
  - Tell the user in plain words which records are only in that archive and on the instance, and by when to fetch them.
- **Minor (m4–m5).**
  - m4. Run it after the t0101 wandb pack (section 6). It only takes wandb_offline/*.tar.gz, so the pack must exist first. The cumulative /root/autodl-tmp/wandb_offline_*.tar.gz at the disk root are rightly left out.
  - m5. Add a Jupyter-token pattern (`token=[0-9a-f]{32,}`) to the scan. MANIFEST's awk splits on spaces, so a path with a space would be miscounted. Both are cosmetic for a user-only archive, but the scan matters if any of it later goes to GitHub.

## 6. The one-off wandb pack and its download

- **The pack is right, with one change.**
  - t0101_*/wandb/offline-run-* goes into a fresh wandb/ folder, then into wandb_offline/lm05b-ablations-0101_wandb.tar.gz.
  - The sync line is `wandb sync --project lm05b-ablations wandb/offline-run-*`. The four offline runs are under runs/t0101_*/wandb/, as the worker logs show (e.g. …/t0101_l2_mid4x2/wandb/offline-run-20270101_164710-zsrrz6ua).
  - Make the temp folder on the data disk (e.g. `mktemp -d -p /root/autodl-tmp/tmp`), not /tmp.
- **The download (folded into R-I3).**
  - Chrome does start writing a download to a temporary .crdownload file while its save dialog is open, and moves it when the location is chosen. For a file of about 10 MB the transfer is over in seconds, so a shutdown a minute later would not lose those bytes.
  - But the built-in browser is the Claude app's Electron shell, and I can't confirm that it behaves the same. If the dialog is cancelled or left unanswered and the app closes, the temporary file is removed.
  - So start the download as soon as the pack exists, right after l1 ends (about 20:10), not at the last minute. Shut down only after the records archive is made as well. Tell the user that arrival is not confirmed, and that the same pack is on the data disk (wandb_offline/ and inside lm05b_records_0101.tar.gz).
- **Minor (m6).** Packing after the runs end fits the user's standing wish only partly: the runs can be watched only after the fact. That was already true on 12-31 (offline mode, since api.wandb.ai answers 403 here), so say so in the report.

## Reads (instance, GET through getn, cache no-store)

| Time | Path (under /root) | Result |
|---|---|---|
| 16:51:40 | autodl-tmp/lm05b_agents/abl_0101/abl_0101.sh | 6762926e8c2b9dfc |
| 16:51:40 | …/abl_0101/specs_0101.txt | 65479810966c530b |
| 16:51:41 | …/abl_0101/gen_0101.py | a9e81badfe5fba71 |
| 16:51:41 | …/abl_0101/check_abl_0101.py | f18bf4ee85fa4108 |
| 16:51:41 | …/abl_0101/watch_switch_0101.py | 02c2d1b0a30c1064 |
| 16:51:41 | autodl-tmp/lm05b/lm05b/config.py | 7723c7877cd9e18e |
| 16:51:41 | autodl-tmp/lm05b/lm05b/model/model.py | 039967d280420bd3 |
| 16:51:41 | autodl-tmp/lm05b/lm05b/tools/flops.py | 34fe0b6808953bdb |
| 16:51:41 | autodl-tmp/lm05b_agents/decisions.md | read but not hashed (too large for the in-page hash; re-read) |
| 16:52:06 | autodl-tmp/lm05b_env.sh | 6f860fc1272557b5 (the hash self-test) |
| 16:52:06 | autodl-tmp/lm05b_agents/decisions.md | 2f75bc30f2dd0c20 |
| 16:52:16 | …/abl_0101/records/check_abl_0101.json | 51de8c52b37d06b8 |
| 16:52:16 | …/abl_0101/records/worker_gpu0.log | f23364c13add95e2 |
| 16:52:16 | …/abl_0101/records/worker_gpu1.log | af27f073b1582709 |
| 16:52:16 | …/abl_0101/records/watch_switch_0101.log | 92dea667bd2631a0 |
| 16:52:17 | autodl-tmp/runs/t0101_l2_mid4x2/config.json | d50e2a5b44200521 |
| 16:52:17 | autodl-tmp/runs/t0101_l3_dense12/config.json | 5e698e2e7bc7213b |
| 16:52:39 | autodl-tmp/runs/t1231_a0_base_s1/config.json | 239ef1b0970eaa84 |
| 16:52:39 | autodl-tmp/runs/t1231_a8_zloss/config.json | 4032895b5b3b406d |
| 16:57:24 | autodl-tmp/runs/t1231_a0_base_s1/DONE | 200 (2026-12-31T12:27:10) |
| 16:57:24 | autodl-tmp/runs/t1231_a0_base_s1/metrics.jsonl | 200, 778,674 chars (not hashed) |

That makes 60 GETs today in all. None wrote anything.
