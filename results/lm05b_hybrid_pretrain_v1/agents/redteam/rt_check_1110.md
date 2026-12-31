# rt_check_1110: red-team review of the 12-31 tiny ablations (abl_1231)

Reviewer: standing red team, independent subagent. Brief: rt_brief_1110.md (sha16 da65c08c88ad3518), plus the coordinator's update after 11:03. That update said the workers started at the user's 10:58 instruction, GPU 0 at 11:01:44 and GPU 1 at 11:03:07, and that dec_1105_add.md (dac8a2929a614687) is to be reviewed instead of dec_1110_draft.md. Under the updated rule, "blocking" means a running or queued run must be stopped. Written 2026-12-31 about 11:20 +08.

**Method.** I read these container files in full: abl_1231.sh (b7c2fa1c51039112), specs_1231.txt (df83bb061190fe7e), check_abl_1231.py (9c7915992fe605a6), dec_1110_draft.md (3780658a7db9c2ac), dec_1105_add.md (dac8a2929a614687) and upload_js.txt. On the instance I made 42 GETs through `getn` (Jupyter contents API, cache no-store) between 10:55:42 and 11:12:38 +08, all HTTP 200, listed at the end. I made no writes on the instance, used no terminal, and called neither `sh2` nor `put`. `JT`, `getn`, `sh2` and `put` were not touched. All my REPL names start with `rt1110_`, and I created no page (window) globals. One `browser.tabs.switch` went to the tab that was already active, with no navigation.

**Hashes checked by GET.** run_train.sh db5848c6c49c9d23, ablations.sh f0f52e9f555dc0ad, abl_1231.sh b7c2fa1c51039112 (at 10:55:45 and again at 11:08:59, while running), specs_1231.txt df83bb061190fe7e, check_abl_1231.py 9c7915992fe605a6. decisions.md hashed to 478f9eb4817369e4 at 11:12:38; its tail from byte 374,575 (6,724 B) hashes to dac8a2929a614687, the same as dec_1105_add.md.

**Local check (container only).** I replicated abl_1231.sh lines 31–43 on specs_1231.txt and passed the eight resulting argv lists to a copy of the parser in train.py lines 183–186. All eight parse as intended.

**Result: blocking 0, important 5, minor 10.**
- No running run needs to be stopped: t1231_a0_base_s1 (GPU 0) and t1231_a0_base_s2 (GPU 1).
- No queued run needs to be stopped. On GPU 0: a4_value_residual, a6_xsa, a8_zloss. On GPU 1: a5_peri_ln, a7_relu2_pm, a8_zloss_1e-4.
- All five important items can be fixed while the queue runs. I3 has a deadline of about 13:45.

## Blocking

None. In brief:
- **Configs match 12-25.** Each fresh run's config.json equals the 12-25 tiny_a0_base_s1 config except for run_name, seed (s2 only) and six new fields that are off or logging-only (M5).
- **Losses match 12-25.** Losses are equal to 12-25 at steps 1 and 10.
- **Overrides are applied correctly.** Each queued override reaches the intended field (check JSON and the parser replica), and its code path is consistent (layers.py, model.py, param_specs).
- **The wrapper is safe.** It cannot power off the machine or delete anything outside its own run directories, and cloze and training exclude each other in both directions (Q1).

## Important (fix before results are read)

**I1. The decision line departs from G1's export clause without saying so.**
- **What G1 and the 12-25 entries say:**
  - AGENTS.md line 31 (G1) ends with "只采纳不影响 Qwen3.5 导出的改动".
  - decisions.md line 36 (12-25): a4/a5/a12 "could not be adopted under the export goal".
  - decisions.md line 82: "Every choice keeps the Qwen3.5 export".
  - config.py lines 94–101 (`hf_compatible`) mark mlp_type≠swiglu, peri_ln, value_residual and xsa as not in Qwen3.5.
- **What the registration says:** dec_1105_add.md line 6 calls a gain "a candidate for the next model … weighed against writing our own inference code". Line 5 quotes G1 only for the threshold.
- **Why it matters:** dropping the export for a later model changes the project goal (AGENTS.md line 5), and that needs the user (AGENTS.md line 9).
- **Fix: amend line 6 before results to say:**
  - Under G1, none of a4–a7 can be adopted.
  - A gain only informs a user decision on whether a later model may give up the Qwen3.5 export, and with it the HF Qwen3_5 / vLLM / SGLang path.
  - Only the z-loss rows (a8) keep the export, so they are the only rows G1 can adopt.

**I2. "log-Z steadier" has no registered statistic.**
- dec_1105_add.md line 6 says "its log-Z curve decides whether the next model uses it from the start".
- **What the runs record:**
  - train/logz, the mean log Z per token, every 10 steps (train.py lines 336–338 and 361).
  - diag/logz_mean every 1000 steps (model.py line 276).
  - Not the z term itself: z_sum is not accumulated.
- **Yardstick from 12-25:** final train/logz was 14.997 (s1) and 15.267 (s2), a seed spread of 0.27.
- **Fix before results:** name the statistic, the window and the comparison. For example: "mean train/logz over the last 100 logged steps, and its largest rise over any 200-step window after step 1000; 'steadier' only if both lie outside the range of the two fresh seeds".
- **Same gap for throughput:** register how the "median throughput" is computed. summarize_runs.py lines 46–50 read only val/*bpb, so neither support number in line 5 comes from the registered command.

**I3. The learned switch parameters are never recorded, and the checkpoints that hold them are deleted.**
- **What is not logged:**
  - vr_logit (layers.py 304–306).
  - xsa_gate (layers.py 307–308). It is zero-initialised, so the layer is plain attention at init; config.py line 60 calls it "learnable gated".
  - The 16 Peri-LN gains (model.py lines 32 and 35).
- **Why they are lost:** train.py logs only Muon update ratios and the GDN A/dt values. run_diagnostics (model.py 263–285) logs gate means, logits, sinks and residual RMS. The wrapper then removes ckpt/ on success (abl_1231.sh line 67).
- **Consequence:**
  - For a6, a "no clear difference" result cannot be told apart from an XSA gate that stayed near 0.
  - For a4, the result cannot be told apart from a mix that went to 0 or 1.
- **Fix without stopping anything:** run a CPU-only reader that copies these tensors from each newly completed checkpoint of t1231_a4_value_residual, t1231_a5_peri_ln and t1231_a6_xsa. Constraints for the reader:
  - nice 19, one thread.
  - Writes only to abl_1231/records/.
  - Its command line contains none of the names in abl_1231.sh line 53.
- **Windows:** keep_last 1 keeps step_00007000 only from step 7000 until the 7630 save.
  - a4: about 13:45–13:52.
  - a5: about 13:46–13:53.
  - a6: about 15:10–15:17.
- **Fallback:** register the limitation instead.
- **Wording to add to the registration:**
  - XSA is tested in its gated, zero-initialised form.
  - Value residual is a per-KV-head sigmoid mix that starts at 0.5 (layers.py 334).

**I4. The switches are screened at the learning rate G1 rejected.**
- tiny.yaml line 10 sets lr 2e-3, the 12-25 base.
- G1 moved stage 1 and the anneal to 4e-3 (decisions.md line 83: 1.2138 → 1.2088).
- Peri-LN and z-loss are stabilisers, and with the residual tricks their effect can depend on the learning rate. A tiny result at 2e-3 therefore says less about a next model trained near 4e-3.
- **Not a reason to stop:** the 12-25 setup is what was asked for, and it keeps the reproducibility check.
- **Fix:** name this in line 7's limits, and run any proxy confirmation (line 6) at the adopted learning rate.

**I5. A worker that stops cannot be resumed with the registered files.**
- abl_1231.sh line 45 refuses any existing run directory, finished ones included, with exit 2. The 12-25 ablations.sh skipped DONE runs instead (line 66).
- **What a stop does:** any stop ends the rest of that GPU's list, and restarting the same files fails at its first line. Possible causes are:
  - a refusal at lines 50–59;
  - rc 3 or 4 at lines 68–69;
  - a manual SIGTERM.
- **Triggers to avoid until about 16:45:**
  - **(a) The pgrep at line 53 is broad.** `pgrep -f` matches any command whose arguments contain run_cloze_0900, verify_export_0900, export_floor_0900, lm_eval or eval_model. A routine `sha256sum`, `grep` or `cat` of the cloze scripts in the terminal at a run boundary therefore stops that worker. Boundaries are about 12:27/12:28, 13:52/13:53 and 15:17/15:18.
  - **(b) The free-space check at lines 56–59** refuses below 4 GiB. Writing more than about 1–1.5 GiB on the data disk before a boundary can trigger it. One example is re-exporting E22889 for its descriptive run, about 2.1 GB in fp32 (dec_1105_add.md line 3).
- **If a worker stops anyway:** continue with a new specs file that lists only the remaining lines, registered with its hash. Do not edit abl_1231.sh or specs_1231.txt.

## Minor

**M1. Disk space is adequate at 6.43 GiB free.**
- 6,908,461,056 B were free at 11:01:44 (worker_gpu0.log line 2).
- **Checkpoint size:** one tiny checkpoint is about 0.71 GB.
  - model.pt: about 72.5M × 4 B ≈ 0.29 GB.
  - optim.pt: about 38.8M NorMuon × 4 B + 33.7M AdamW × 8 B ≈ 0.43 GB, using the split in the worker logs' [train] line.
  - ablations.sh line 13 estimated about 0.9 GB.
- Each run holds two checkpoints during a save (train_utils.py 73–92).
- **Margins:** worst case is about 3.8 GiB free while both runs are saving, and about 5.0–5.7 GiB at each later run start.
- **Limits of the check:** the 4 GiB check (abl_1231.sh 56–59) does not count what the other worker's run still needs.
- **Other uses of space:**
  - Each run's end adds a cumulative pack of about 13–16 MB. pack_wandb_offline.sh lines 10–15 pack every offline run under runs/ (12,551,094 B at 03:29, decisions.md line 188).
  - The pack's staging copy goes to /tmp on the system disk (line 7), which had 4 GB free in status.json at 11:06:06.
  - A failed run keeps its ckpt/, because line 65 removes it only on rc 0.

**M2. The CPU check does not exercise the launch path.**
- **What it does:** it splits overrides in Python (check_abl_1231.py 63–64) and builds the model on the CPU only (80–84).
- **What it skips:** train.py's parser, the optimizer grouping, CUDA kernels and torch.compile.
- **What I verified by reading instead:**
  - train.py 183–186 (nargs "*", action extend) parses the wrapper's argv as intended; the replica confirms all eight argv lists.
  - param_specs (model.py 297–349) puts relu2's `up` on NorMuon (336), vr_logit and xsa_gate on AdamW scalars (317–319) and the Peri-LN gains on AdamW norms (338–339).
  - param_specs raises on any mismatch (344–348).
- **Remaining risk:** the VR, XSA, Peri-LN and ReLU² paths have not run on GPU under compile in this project's queues, because the 12-25 queue skipped them. A start-up failure would cost three attempts (run_train.sh 36–39, about 5 min) and leave a run directory without DONE, which then hits I5.
- Don't run a GPU smoke test now: it would trip the next idle check (abl_1231.sh line 50).

**M3. The throughput support numbers are confounded.**
- **(a) A new per-source pass since 12-25.** The no-grad per-source forward every 100 steps (train.py 311 and 320–329; config.py 204) lowers logged tokens/s by about 4.5% in each hundredth window. From worker_gpu0.log:

  | Step | Tokens/s |
  |---|---|
  | 100 | 205.5k |
  | 110 | 196.4k |
  | 210 | 196.1k |
  | 310 | 195.1k |
  | 410 | 195.0k |

  A median is robust to this dip.
- **(b) CPU contention.**
  - Two runs at OMP_NUM_THREADS=8 each (run_train.sh 18) share 8 cores, as on 12-25. Throughput was a median of 204.6k and 205.3k tok/s then and is about 203.7k–205.7k now.
  - Between 11:07 and 11:11 the browser tool's automatic page preview showed a CPU-side model job in the terminal ("attention backend sdpa, GDN backend torch", 25 → 75 of 201 documents). The 1-minute load average was 19.94 at 11:07:33 and 6.51 at 11:11:44. This was not a getn read and is not verified.
  - Keep such jobs at nice 19 with at most 3 threads, and log their windows next to the throughput numbers.

**M4. wandb delivery.**
- The runs log offline ("wandb mode=offline project=lm05b-ablations" in both worker logs).
- **Problems with the per-run archive:** pack_wandb_offline.sh's per-run archive mixes both projects, and its own comment syncs with `--project lm05b` (line 3), which would file the ablations under the main project.
- **For the Mac:** use the pack loop's per-project archive (status.json wandb_pack.log at 10:59:35: "lm05b-ablations: 10 runs, 3.5M") with `wandb sync --project lm05b-ablations`.
- Line 7 could also say which archive goes to ~/Downloads and when, for example after each pair (decisions.md lines 152 and 189 describe the earlier deliveries).

**M5. The reproducibility check is sharper than registered.**
- **Config differences from 12-25 are only off or logging-only fields:**
  - model.gdn_a_max 0 and gdn_g_floor 0, used only when > 0 (gdn.py 290 and 297).
  - train.optim.qk_gain_wd 0 (train.py 296–297 and 344).
  - train.allow_config_change false, which matters only on resume.
  - train.gdn_stats_interval 50 and source_loss_interval 100, both logging.
- **Data order is fixed:** the loader is a pure function of (seed, step, cursors) (loader.py 3–6 and 105).
- **Losses agree:**
  - Equal at steps 1 and 10.
  - s1: within 0.0100 over 46 logged steps to step 450.
  - s2: within 0.0175 over 34 logged steps to step 330.
  - That is GPU nondeterminism.
- **Wording:** line 5's reason "the training code changed" can say this. A fresh-versus-old gap above 0.003 at step 7630 would then point to nondeterminism or an unlogged change, which is worth one line in the result.

**M6. Comparison design (no change needed).**
- Variants use seed 1234 (tiny.yaml line 4), so they differ from both reference seeds in init and data order (train.py 207 and 212–213).
- Each comparison therefore carries about √1.5 seed standard deviations of noise.
- With the 12-25 gap of 0.0010, the 0.003 floor binds (decisions.md line 46). That is about 2.7 noise standard deviations.
- A result inside ±0.003 means "no clear difference", not "no effect".
- The a8 pair (1e-5 vs 1e-4) shares seed and data, so its difference is the cleanest in the set. Line 6 already treats it that way ("described, not tested").

**M7. The entry's time label conflicts with the start times.**
- Line 4 labels the entry "11:05 decision (registered before any ablation run)", but the workers started at 11:01:44 and 11:03:07.
- The container copy of the append script is dated 11:01:14 (dec_js.txt), so the append probably came before the first start. `getn` gives no modification times, so this is unverified.
- Give the entry its real append time.

**M8. Process note.** AGENTS.md line 18 says the red team is read-only and does not touch the instance ("只读，不接触实例"). This review read the instance by GET only, as the brief required. The charter and practice differ (see also decisions.md lines 173 and 189), so the charter text is worth aligning.

**M9. ReLU² naming.**
- The 12-25 queue defined a7_relu2 at d_ff 1536 (ablations.sh line 42). The parameter-matched a7_relu2_pm is a new definition, which line 4 states as "my choice".
- The parameter match is correct: 2 × 512 × 2304 = 3 × 512 × 1536 = 2,359,296 per MLP, and params_mlp is 18,874,368 (check_abl_1231.json line 6).
- Keep the `_pm` suffix in every table, because this result does not answer the plan row at 1536.

**M10. Not verifiable by GET.**
- The code-change dates in line 5 (12-28 and 12-29).
- The proxy's "about 8 to 11 h". This is plausible: about 1.25 GFLOP/token × 3e9 tokens at 33–40% MFU gives about 8.5–10 h.

## Checked, no issue (answers to the brief)

**Q1. Safety.**
- **Power-off:**
  - The wrapper forces AUTO_SHUTDOWN=0 (abl_1231.sh line 61).
  - run_train.sh powers off only when AUTO_SHUTDOWN is "1" (lines 43–46).
  - The watchdog's idle shutdown is not armed (status.json: `idle_shutdown_armed` false).
- **Deletion and overwrites:**
  - The wrapper deletes only its own run's `$dir/ckpt` (line 67) and writes only DONE and records/.
  - run_train.sh removes only its own status file (lines 26 and 41) and writes new logs.
  - train.py writes only runs/<run_name> (lines 204 and 274–279).
  - The pack script writes a new timestamped archive and removes only its own mktemp folder (lines 7 and 14–16).
- **Collision with cloze runs:** excluded in both directions.
  - The wrapper's line 53 runs before each run.
  - run_cloze_0900.sh lines 99–100 refuse with exit 3 while lm05b.train or run_train is running.
  - The GPU readings at both starts were header-only with memory.used 0 MiB (records/compute_apps_*_110144.csv and _110307.csv). So the two-line test at line 50 works in this container.
- **GPU and disk state after a stop:** a stopped run saves a checkpoint and exits with status 3 (train.py 171–173 and 434–440; run_train.sh 32), which stops the worker (lines 68–69). Disk: see M1.

**Q2. Fidelity.**
- **Launch matches 12-25:**
  - Same as ablations.sh lines 69–72 and ablations_parallel.sh lines 12 and 14 (CUDA_VISIBLE_DEVICES=k, NGPU=1, 60 s stagger).
  - run_train.sh is unchanged by hash.
- **Run directory:** out_dir/run_name = /root/autodl-tmp/runs/t1231_<name> (tiny.yaml line 3, train.py line 204), which is the path the wrapper uses in lines 37, 45 and 66–67.
- **Seeds:** 1 and 2 for the base runs, and 1234 for the variants as on 12-25 (check JSON lines 1–8).
- **Number parsing:** numeric strings are parsed by field type (config.py 232–243 and 308), so z_loss 1e-05 and 0.0001 arrive as floats (check JSON lines 7–8).
- **Geometry:** world 1, accum 2 (worker logs).
- **Config diff against 12-25:** only the fields listed in M5.

**Q3. Validity.**
- **G1 tooling:**
  - The G1 command and its flags exist (summarize_runs.py 93–99).
  - The seed runs must end at the same step (lines 60–62).
- **Evaluation:**
  - An evaluation at the final step 7630 is guaranteed (train.py line 388).
  - It uses deterministic windows (train_utils.py 199–230).
- **z-loss handling:**
  - Eval BPB and train/loss both exclude the z-loss (model.py 209 and 223–236; train.py 336), so a8's BPB is comparable to the others.
  - The z-loss gradient is d(ce + z·lse²) applied once (model.py 63–66 and 104–110; train.py 334).
- **ReLU² at d_ff 2304:**
  - It matches SwiGLU at 1536 in parameters and matmul FLOPs.
  - It uses the same init (model.py 145–159) and NorMuon on both matrices.
- **z-loss 1e-4:** it has been the main run's value since step 7671 (train.py 88–90), and it is the usual value.
- **Recorded:** per-domain BPB, throughput, max memory, residual RMS (Peri-LN's main diagnostic) and log Z.
- **Missing:** the switch parameters (I3).

**Q4. Resources.**
- Disk: see M1. CPU: see M3.
- **Time:** the 12-25 runs took 1.41 h and 1.42 h at 204.6k and 205.3k tok/s, and the fresh runs are at about 204k–205k.
- The end time of about 16:45 in line 7 holds: about 16:42 on GPU 0 and 16:43 on GPU 1, plus packing and start-up.

**Q5. Registration.**
- **Verified:**
  - Parameter counts (12-25 config.json params; check JSON).
  - Schedule (tiny.yaml; 12-25 decay_start 6104 + 1526).
  - Hashes.
  - P2_RUNS (ablations.sh lines 20–21).
  - Non-embedding deltas (+2, +8,192, +8, 0).
  - The 12-25 seeds: 1.213315 and 1.214288 in metrics.jsonl, matching the G1 entry at decisions.md line 46.
  - Five and six attention layers in the 0.5B model (main_hybrid.yaml lines 6–7).
  - The proxy: 130,115,160 non-embedding parameters (computed from proxy_hybrid.yaml) and 3B tokens (proxy.yaml).
  - The 16% figure (6,291,456 / 38,930,784).
- **Amend:** I1, I2, I3 (wording), I4, M4, M7 and M9.

## Suggestions

1. Register the amendments for I1–I4 now, while no variant has a result. I3 needs a step before about 13:45 (the a4 and a5 windows), or a recorded decision to skip it.
2. Keep the queue window (until about 16:45) free of three kinds of work:
   - cloze/export commands whose arguments contain the line-53 names;
   - data-disk writes above about 1 GiB;
   - un-niced CPU model jobs.
3. Prepare, but do not use unless needed, a `specs_1231b.txt` path for resuming a stopped worker (I5).
4. Plan versus goal:
   - These ablations cannot change the finished model, and under G1 they cannot be adopted for an exportable model.
   - The project's main claim, framing (c) (decisions.md line 159), rests on the cloze criterion pair registered at 10:45, and that now waits until about 16:45.
   - Report the ablations as input to a possible next model, and keep the cloze criterion as the next decision point.

## Reads

All reads were made through `getn` with cache no-store. Times are +08, taken when each GET was issued. Every read returned HTTP 200.

| Time | Format | Characters | Path (relative to /root) |
|---|---|---:|---|
| 10:55:42 | text | 4640 | autodl-tmp/lm05b/scripts/ablations.sh |
| 10:55:43 | text | 933 | autodl-tmp/lm05b/scripts/ablations_parallel.sh |
| 10:55:43 | text | 2633 | autodl-tmp/lm05b/scripts/run_train.sh |
| 10:55:43 | text | 783 | autodl-tmp/lm05b/scripts/pack_wandb_offline.sh |
| 10:55:43 | text | 572 | autodl-tmp/lm05b/configs/train/tiny.yaml |
| 10:55:43 | text | 317 | autodl-tmp/lm05b/configs/model/tiny_hybrid.yaml |
| 10:55:43 | text | 1197 | autodl-tmp/lm05b/configs/data/ablation_mix.yaml |
| 10:55:44 | text | 14449 | autodl-tmp/lm05b/lm05b/config.py |
| 10:55:44 | text | 24943 | autodl-tmp/lm05b/lm05b/train.py |
| 10:55:44 | text | 16698 | autodl-tmp/lm05b/lm05b/model/layers.py |
| 10:55:44 | text | 15865 | autodl-tmp/lm05b/lm05b/model/model.py |
| 10:55:44 | text | 6715 | autodl-tmp/lm05b/lm05b/tools/summarize_runs.py |
| 10:55:44 | text | 4242 | autodl-tmp/runs/tiny_a0_base_s1/config.json |
| 10:55:44 | text | 2696 | autodl-tmp/lm05b_agents/AGENTS.md |
| 10:55:45 | text | 372042 | autodl-tmp/lm05b_agents/decisions.md |
| 10:55:45 | text | 8978 | autodl-tmp/lm05b_agents/cloze_0900/run_cloze_0900.sh |
| 10:55:45 | text | 2144 | autodl-tmp/lm05b_agents/abl_1231/records/check_abl_1231.json |
| 10:55:45 | base64 | 3559 | autodl-tmp/lm05b/scripts/run_train.sh |
| 10:55:45 | base64 | 6270 | autodl-tmp/lm05b/scripts/ablations.sh |
| 10:55:45 | base64 | 5585 | autodl-tmp/lm05b_agents/abl_1231/abl_1231.sh |
| 10:55:46 | base64 | 738 | autodl-tmp/lm05b_agents/abl_1231/specs_1231.txt |
| 10:55:46 | base64 | 6124 | autodl-tmp/lm05b_agents/abl_1231/check_abl_1231.py |
| 11:00:12 | text | 14981 | autodl-tmp/lm05b/lm05b/model/gdn.py |
| 11:00:12 | text | 9838 | autodl-tmp/lm05b/lm05b/train_utils.py |
| 11:00:12 | text | 9371 | autodl-tmp/lm05b/lm05b/data/loader.py |
| 11:00:12 | text | 7959 | autodl-tmp/lm05b/lm05b/optim/build.py |
| 11:00:12 | text | 596 | autodl-tmp/lm05b/configs/model/main_hybrid.yaml |
| 11:06:52 | text | 4942 | autodl-tmp/lm05b_agents/abl_1231/records/worker_gpu0.log |
| 11:06:53 | text | 4103 | autodl-tmp/lm05b_agents/abl_1231/records/worker_gpu1.log |
| 11:06:53 | text | 4411 | autodl-tmp/runs/t1231_a0_base_s1/config.json |
| 11:06:53 | text | 4411 | autodl-tmp/runs/t1231_a0_base_s2/config.json |
| 11:06:53 | text | 44836 | autodl-tmp/runs/t1231_a0_base_s1/metrics.jsonl |
| 11:06:53 | text | 32610 | autodl-tmp/runs/t1231_a0_base_s2/metrics.jsonl |
| 11:06:54 | text | 598392 | autodl-tmp/runs/tiny_a0_base_s1/metrics.jsonl |
| 11:06:54 | text | 597023 | autodl-tmp/runs/tiny_a0_base_s2/metrics.jsonl |
| 11:06:54 | text | 6464 | autodl-tmp/lm05b_agents/status.json |
| 11:08:59 | text | 318 | autodl-tmp/lm05b/configs/model/proxy_hybrid.yaml |
| 11:08:59 | text | 643 | autodl-tmp/lm05b/configs/train/proxy.yaml |
| 11:08:59 | base64 | 5585 | autodl-tmp/lm05b_agents/abl_1231/abl_1231.sh |
| 11:09:35 | text | 55 | autodl-tmp/lm05b_agents/abl_1231/records/compute_apps_t1231_a0_base_s1_110144.csv |
| 11:09:35 | text | 55 | autodl-tmp/lm05b_agents/abl_1231/records/compute_apps_t1231_a0_base_s2_110307.csv |
| 11:12:38 | base64 | 522879 | autodl-tmp/lm05b_agents/decisions.md |

The decisions.md line numbers above refer to the 10:55:45 copy (193 lines), before the 11:01 append. Container-side reads (10:51–11:13) were the brief, the three abl_1231 files, both registration texts, upload_js.txt, the first 600 bytes of dec_js.txt, and the file times of dec_1105_add.md, decisions_before_1105.md and dec_js.txt.
