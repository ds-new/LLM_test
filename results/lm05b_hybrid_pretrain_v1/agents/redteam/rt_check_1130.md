# rt_check_1130: red-team review of the switch poller, the 11:25 amendment and the support-numbers script

**Reviewer:** standing red team, independent subagent. Written 2026-12-31, about 11:35 +08.

**Items reviewed:**
1. `watch_switch_1231.py` (sha16 f99c7eef253fa02c) and its test log `watch_test_1125.log` (7ea9a45e86d89e64).
2. `dec_1125_add.md` (ee37fbe608e5efbb).
3. `analyze_abl_1231.py` (27bebe3e3b50a9a6), the lower-priority item.

Blocking keeps the coordinator's meaning: a running or queued run must be stopped.

**Method:**
- **Instance reads.** 23 new GETs through `getn`, cache no-store, 11:26:13–11:30:20 +08, listed at the end. All returned HTTP 200 except the expected 404 for the poller, which is not on the instance yet. I made no instance writes, used no terminal, made no `sh2` or `put` calls, and left `JT`/`getn`/`sh2`/`put` untouched. All my REPL names start with `rt1110_`.
- **Hashes by GET:**
  - The instance `decisions.md` is 827a8949a9203fa8 (385,356 B). Its tail from byte 381,299 (4,057 B) is ee37fbe608e5efbb, which equals `dec_1125_add.md`.
  - Code as read at 11:26 (byte sizes unchanged since the 10:55 reads):

    | File | sha16 |
    |---|---|
    | model.py | 074023a79c10a794 |
    | layers.py | 8d2a521e3767ca46 |
    | train_utils.py | 1a56e394a9050780 |
    | optim/build.py | d361c4ddc83b6133 |
    | train.py | bc5f138b2b11ead7 |

- **Container tests** (my own, in /tmp, separate from the sync folder):
  - (a) the poller on a fake tree with the real parameter names, distractor norms, a step without DONE and a `.tmp` folder without DONE;
  - (b) load time of a 277 MB fp32 state dict;
  - (c) `analyze_abl_1231.py` against a line-by-line transcription of `summarize_runs.py` lines 22–84 on 8 synthetic run sets.

**Result: blocking 0, important 1, minor 15.** No running or queued run needs to be stopped. The poller is safe to start as planned. The one important finding is about what the registered log-Z statistic measures (section 2). It applies equally to the analysis script, which implements that statistic faithfully.

## 1. watch_switch_1231.py (the I3 poller)

**What checks out:**
- **Agreement with `train_utils.save_checkpoint`** (train_utils.py lines 73–92). The trainer writes model.pt, optim.pt and meta.json into `step_N.tmp`, removes any old `step_N`, `os.replace`s the `.tmp` to `step_N`, and only then writes DONE; it then deletes older steps.
  - The poller reads only folders whose name does not end in `.tmp` (line 91) and which contain DONE (93–94). A folder with DONE therefore always holds a complete model.pt.
  - Once open, a file deleted by the prune or by `rm -rf ckpt` stays readable on Linux. A delete before the open raises an exception and is logged as missed (100–105).
- **Real parameter names**, with no `_orig_mod.` prefix because `compile_blocks` compiles each block in place (model.py 239–241):

  | Run | Parameter names | Count |
  |---|---|---|
  | a4 | `blocks.7.mixer.vr_logit` (layers.py 304–306; only the second attention layer, model.py 129) | 1 tensor, 2 values |
  | a6 | `blocks.3.mixer.xsa_gate`, `blocks.7.mixer.xsa_gate` (layers.py 307–308) | 2 tensors, 4 values each |
  | a5 | `blocks.{0..7}.post_mixer_norm.weight` and `blocks.{0..7}.post_mlp_norm.weight` (model.py 32, 35; the gain is 1 + w, layers.py 29–34) | 16 tensors, 512 values each |

  The suffix filter (line 34) matches exactly these. `input_norm`, `pre_mlp_norm`, `q_norm` and `k_norm` do not match. My test (a) wrote 1, 16 and 2 tensors respectively, skipped the step and the `.tmp` folder that lacked DONE, and ignored the distractor norms.
- **Process checks.** The command line `…/envs/lm05b/bin/python -I watch_switch_1231.py` matches neither abl_1231.sh line 53 (lm_eval, run_cloze_0900, verify_export_0900, export_floor_0900, eval_model) nor run_cloze_0900.sh line 100 (lm05b.train, run_train). nohup, setsid and nice exec into python, and the redirection is not part of any argv.
- **GPU.** `CUDA_VISIBLE_DEVICES` is set empty before torch is imported (line 27, and again in the launch line), and `map_location` is cpu. The poller creates no CUDA context, so the wrapper's idle check (lines 47–50) is unaffected.
- **CPU and IO load.**
  - The poll is one glob of three folders every 10 s.
  - Each new checkpoint costs one model.pt load, about 0.29 GB from page cache; test (b) took 0.11 s of CPU on one thread.
  - That is about 24 loads over the queue, at nice 19 with one torch thread.
  - Peak memory is about 0.3 GB for torch plus 0.3 GB per load.
  - Writes are under 2 MB in total: a5's JSONs carry 8,192 values each, about 0.2 MB.
  - Against two training runs at about 204k tok/s each, this is negligible.
  - Holding the final model.pt open for about a second while the wrapper's next free-space check runs costs 0.27 GiB at that check. There are about 5.0–5.7 GiB free at run starts, so it does not matter.

**Minor findings:**

- **W1. A 10 s poll will not reliably catch `step_00007630`.**
  - **The window.** The checkpoint exists only between its DONE and the wrapper's `rm -rf "$dir/ckpt"` (abl_1231.sh 66–67). In between come: wandb finish, process exit, the exit pack (run_train.sh 42), and DONE. At the stage-1 end this sequence took about 4–5 s from DONE to the pack archive's name (DONE 22:35:28, archive wandb_offline_20261229_223532, mtime 22:35:33; decisions.md line 178). The abl_1231 rm follows the pack directly, so expect a window of about 5–7 s and a catch probability of roughly 50–70%.
  - **Why `step_00007000` is a sound fallback.** With the 1-sqrt cooldown from step 6104 (build.py 105–123), the updates after step 7000 carry only about 1.1% of the run's LR integral (about 70 of 6,513 LR-weighted steps). The step-7000 values are therefore very close to the final ones for these Adam-trained scalars.
  - **Options:**
    - Register step 7000 as the last guaranteed read and treat 7630 as a bonus.
    - Or poll every 1 s for a run once its `step_00007000` has been read; one glob per second is negligible.
  - **Measure the window first.** It can be measured on the base runs at about 12:27/12:29, before a4/a5 need it: compare the 7630 eval record's `time` in metrics.jsonl with the worker log's "end … rc=0" line.
- **W2.** A failed read is marked seen (line 104) and never retried. A transient error other than deletion would lose that checkpoint. Retry while the folder still exists, up to 3 times.
- **W3.** The docstring says "a checkpoint deleted while it is read is logged as missed" (line 11). In fact a delete after the open does not interrupt the read; only a delete before the open is missed. This is wording only.
- **W4. The container test log does not show the cases it is cited for.**
  - Every step folder in the listed tree has DONE (lines 3–19).
  - Pass 1 already wrote a4's step 2000 (line 23), which contradicts the pass-2 header "step 2000 of a4 now complete" (line 28).
  - The `.tmp` case was tested with a DONE inside the `.tmp` folder, so only the name filter was exercised.
  - My test (a) covers the no-DONE cases. For the registered evidence, rerun with the tree printed before each pass.
- **W5. Empty records would be silent.** If no name matched, the poller would quietly write "0 tensors: none" records (line 109). Expected counts per run (a4 1, a5 16, a6 2) would turn that into a logged error.
- **W6.** The poller loads all of model.pt to extract at most 16 small tensors. `torch.load(..., weights_only=True, mmap=True)` would page in only those; test (b) took about 0 s with mmap. This is optional.

The deadline of 18:30 and the stop when all three runs have DONE are both fine. If a worker is restarted later from a new specs file, restart the poller too.

## 2. dec_1125_add.md (the amendment)

**Accuracy.** It states my record correctly:
- counts, and no stop;
- I1: the export clause holds, none of a4–a7 can be adopted under G1, and only the z-loss rows can be;
- I3 wording: gated XSA with the gate at zero at init, and a per-KV-head sigmoid mix starting at 0.5;
- I4, I5, M4–M6 and M9.

`decisions.md` holds it byte for byte.

**Well-definedness.** The I2 statistics are well defined, and `analyze_abl_1231.py` implements them exactly:
- **Level:** the mean of the last 100 train/logz records. Records exist at step 1 and every 10 steps (train.py 340, 357–369), so this is steps 6640–7630.
- **Rise:** the trailing 10-record mean, both ends at or after step 1000, the maximum over pairs at most 200 steps apart, and the result can be negative.
- **Steadier:** both values strictly below the smaller seed value.
- **Throughput:** the median of perf/tokens_per_sec over steps 1000–7630.

**Important:**

- **D1. The registered log-Z rule measures the cooldown climb, which z-loss suppresses by construction, not log-Z instability.**
  - **Evidence.** I computed the registered statistics on seven 12-25 tiny runs (metrics.jsonl GETs 11:29–11:30). In every run the "largest rise" lies in the cooldown, which starts at step 6104. It is 2–3× the largest rise of the stable phase, steps 1000–6100. Log Z climbs from about 14.1–14.7 at step 6100 to 14.9–15.3 at 7630 in all runs. The registered level (steps 6640–7630) sits at the top of that climb.

    | 12-25 run (seed) | Registered rise (window) | Stable-phase rise, 1000–6100 (window) | Log Z at 6100 → 7630 | Level |
    |---|---|---|---|---|
    | a0_base_s1 (1) | 0.224 (6190–6390) | 0.071 (5370–5570) | 14.08 → 15.00 | 14.816 |
    | a0_base_s2 (2) | 0.229 (6210–6410) | 0.090 (5130–5320) | 14.36 → 15.27 | 15.112 |
    | a3_muon_plain (1234) | 0.203 (6230–6420) | 0.092 (5650–5790) | 14.09 → 14.98 | 14.838 |
    | a3_no_cwd (1234) | 0.217 (6500–6700) | 0.081 (5650–5780) | 14.09 → 14.97 | 14.818 |
    | a14_finephrase (1234) | 0.235 (6170–6370) | 0.121 (5480–5650) | 14.50 → 15.26 | 15.121 |
    | a0_lr1e-3 (1234) | 0.138 (6350–6550) | 0.103 (5650–5780) | 14.67 → 15.12 | 15.061 |
    | a0_lr4e-3 (1234) | 0.262 (6520–6720) | 0.093 (5650–5810) | 13.63 → 14.88 | 14.645 |

  - **Why both halves of the rule favor z-loss mechanically.** The penalty acts on lse² (model.py 63; train.py 334), so it lowers both the level and the cooldown climb by design. "Steadier" would therefore be declared whenever the penalty bites, which says nothing about stability.
  - **Chance pass rate.** Where the penalty does not bite (a weak 1e-5), comparing one run with the smaller of two seeds passes by chance about one time in three (three exchangeable runs).
  - **Data-order confound.** Even the stable-phase maxima are data-driven. Four of the five seed-1234 runs peak at the same steps (about 5650–5810, the data order of seed 1234), so the seed-1/2 reference is not paired with the seed-1234 z-loss runs.
  - **Fix before any result is read** (and give the script a new hash):
    - **Option (a):** call the log-Z part a manipulation check expected to hold, and let the z-loss decision rest on BPB.
    - **Option (b):** measure steadiness in the stable phase (steps 1000–6100). Require a margin, for example below the smaller seed value by more than the two seeds' difference (0.019 on the 12-25 seeds). Name the data-order caveat.
    - **Either way:** report the cooldown climb (log Z at 7630 minus at 6100) and both rises descriptively.

**Minor:**

- **D2.** Line 1 says "except run_name, the seed and six fields". Only s2's seed differs from 12-25; s1 is seed 1 in both runs.
- **D3.** Line 7 gives only GPU 0's run boundaries (about 12:27, 13:52, 15:17). GPU 1's come about 1.5 min later: about 12:28–12:29, 13:53–13:54, 15:18–15:19 (worker logs, 11:01:44 vs 11:03:07).
- **D4.** Line 5 says the poller copies "each completed checkpoint". With W1, step 7630 will often be missed. Name `step_00007000` as the last guaranteed read, so that a 7630 miss is expected rather than a limitation.

## 3. analyze_abl_1231.py (support numbers)

**Agreement with summarize_runs.py.** It agrees with the registered command:
- Same reference (the mean of the two seeds' final mean BPB), gap (|s1 − s2|, which equals max − min), threshold (max(3·gap, 0.003)), delta and strict-inequality classes. Compare summarize_runs.py 55–84 with lines 136–161 here.
- Same "keep the last record of a repeated step" (summarize_runs 30–33 vs line 52).
- The last-3 table matches `--last 3`.
- Test (c): on 8 synthetic sets the reference, gap, threshold, every delta and every class (final step and last-3) were bit-identical with the transcription, 0 failures.
- It reads only metrics.jsonl and DONE, refuses to overwrite either output (lines 115–118), writes through `.tmp` and a rename, and uses the stdlib only under `python3 -I`.
- It implements the I2 wording exactly, including the rule criticised in D1. If D1 is fixed, the script must change with it.

**Minor:**

- **A1.** Its "must agree" check is done by hand, and it requires DONE while summarize_runs does not. A run with a 7630 evaluation but no DONE would therefore be "missing" here (line 127) but classified there. Report both tables side by side.
- **A2.** The docstring promises per-domain last-3 differences (lines 11–13). The comparisons hold only final-step per-domain deltas (line 161); per-run `last3_domains` are computed (90–91) but have no reference or delta.
- **A3.** The reproducibility check records the old final step (line 183) but does not require it to equal the new one.
- **A4.** A domain missing at the final evaluation would raise a TypeError (lines 87, 147, 161) instead of a clean refusal. This is unlikely, since `evaluate_bpb` always writes all five domains.
- **A5.** The docstring says every run must end at the same final step unless `--partial`. A finished variant with another final step is marked missing (154–155) rather than refused. This is harmless but differs from the text.
- **A6.** The CPU-job windows that I2 requires next to the throughput median are not in the output and must be added by hand.

## Reads

All reads were made through `getn` with cache no-store. Times are +08, taken when each GET was issued.

| Time | Format | Status | Characters | Path (relative to /root) |
|---|---|---|---:|---|
| 11:26:13 | base64 | 200 | 520569 | autodl-tmp/lm05b_agents/decisions.md |
| 11:26:14 | base64 | 200 | 21435 | autodl-tmp/lm05b/lm05b/model/model.py |
| 11:26:14 | base64 | 200 | 22557 | autodl-tmp/lm05b/lm05b/model/layers.py |
| 11:26:14 | base64 | 200 | 13293 | autodl-tmp/lm05b/lm05b/train_utils.py |
| 11:26:14 | base64 | 200 | 10752 | autodl-tmp/lm05b/lm05b/optim/build.py |
| 11:26:14 | base64 | 200 | 33698 | autodl-tmp/lm05b/lm05b/train.py |
| 11:26:15 | text | 404 (expected: not yet on the instance) | 12 | autodl-tmp/lm05b_agents/abl_1231/watch_switch_1231.py |
| 11:26:15 | text | 200 | 18400 | autodl-tmp/lm05b_agents/abl_1231/records/worker_gpu0.log |
| 11:26:15 | text | 200 | 17553 | autodl-tmp/lm05b_agents/abl_1231/records/worker_gpu1.log |
| 11:29:55 | text | 200 | 598392 | autodl-tmp/runs/tiny_a0_base_s1/metrics.jsonl |
| 11:29:56 | text | 200 | 597023 | autodl-tmp/runs/tiny_a0_base_s2/metrics.jsonl |
| 11:29:57 | text | 200 | 598186 | autodl-tmp/runs/tiny_a3_muon_plain/metrics.jsonl |
| 11:29:57 | text | 200 | 597382 | autodl-tmp/runs/tiny_a3_no_cwd/metrics.jsonl |
| 11:29:57 | text | 200 | 598305 | autodl-tmp/runs/tiny_a14_finephrase/metrics.jsonl |
| 11:29:58 | text | 200 | 598325 | autodl-tmp/runs/tiny_a0_lr1e-3/metrics.jsonl |
| 11:29:58 | text | 200 | 597900 | autodl-tmp/runs/tiny_a0_lr4e-3/metrics.jsonl |
| 11:30:19 | text | 200 | 598392 | autodl-tmp/runs/tiny_a0_base_s1/metrics.jsonl (second pass, stable/cooldown split) |
| 11:30:19 | text | 200 | 597023 | autodl-tmp/runs/tiny_a0_base_s2/metrics.jsonl (second pass) |
| 11:30:19 | text | 200 | 598186 | autodl-tmp/runs/tiny_a3_muon_plain/metrics.jsonl (second pass) |
| 11:30:20 | text | 200 | 597382 | autodl-tmp/runs/tiny_a3_no_cwd/metrics.jsonl (second pass) |
| 11:30:20 | text | 200 | 598305 | autodl-tmp/runs/tiny_a14_finephrase/metrics.jsonl (second pass) |
| 11:30:20 | text | 200 | 598325 | autodl-tmp/runs/tiny_a0_lr1e-3/metrics.jsonl (second pass) |
| 11:30:20 | text | 200 | 597900 | autodl-tmp/runs/tiny_a0_lr4e-3/metrics.jsonl (second pass) |

**Container reads, 11:21–11:27:** `watch_switch_1231.py`, `watch_test_1125.log`, `dec_1125_add.md` and `analyze_abl_1231.py`, plus the folder listing with file times.

**Note on the terminal preview:** the browser tool's automatic preview showed the terminal at 11:23–11:30. A CPU job was running at "100 / 201 documents" with load averages of 8–9 at those times, and the runs showed 195.4k–205.5k tok/s. This was not a getn read and is not verified.
