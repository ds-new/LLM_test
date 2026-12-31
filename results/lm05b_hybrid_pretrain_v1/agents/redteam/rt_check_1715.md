# Red team check 17:15: descriptive queue, cloze verdict, ablation classification, wandb pack

Standing red team, prefix `rt1715_`, started 2026-12-31 17:15 +08.

How this was done:
- Read-only GETs through `getn` with cache no-store (list at the end). No writes on the instance, no terminal, no `sh2` or `put`; page globals untouched.
- Arithmetic ran in Claude Science cells on the linked computer.
- Item 1 was written first, at about 17:27, and its summary was sent to the coordinator at once.

## 1. desc_queue_1715.sh (1bc038a48066e325, container only)

**Counts for item 1: 0 blocking, 0 important, 7 minor.** The queue can start as written. Nothing in it deletes or overwrites what it should not, and the minors cost at most some GPU minutes or need a manual step after a failure.

### What I checked, and what holds

**The registered scripts on the instance**, by GET, all match the 10:45 hashes (decisions.md 10:45 entry):
- run_cloze_0900.sh a1de4cdad6cbdfe6, env_0900.sh dbfdb04c78479af3, export_floor_0900.py 4127532f8185527b, verify_export_0900.py 0049144f4e012f3a, precheck_0900.py 1119843fb06ee5d7 and bootstrap_0900.py 339f179e64fa29be;
- check_1415_ddconv.py is 30e958f3d135fe78, the reviewed 12-28 version.

**The queue calls each script as registered.** The export command, the env_0900.sh wrapper with `python -I` for the check and the pre-check, the arguments, and RC_TOKENIZER for Pythia all match the scripts' own usage lines.

**Every input exists, and nothing would be skipped by mistake** (GETs 17:19–17:21):
- **Checkpoints:** model.pt is not read, but meta.json and DONE exist for 22889, avg_last4 (averaged_from the 4 anneal checkpoints) and the three arms at step 23289 (tokens 24,420,286,464).
- **References:** Pythia step143000, step19000 and step14000, the main/ tokenizer, and both DataDecide-530M downloads (SOURCE.json 2,394,356,249 B and 2,394,354,157 B).
- **No stale exports:** none of the seven export or conversion folders exists, and no `.tmp` either.
- **No earlier outputs:** none of the ten NAME.log files exists, so no model would be skipped as done.

**Pre-checks:**
- The three Pythia pre-checks (10:33) have ok true, add no special token, and their `tokenizer_dir` is exactly "/root/autodl-tmp/models/pythia-410m/main", the string the queue passes. So run_cloze_0900.sh will accept them.
- The two old pre-checks that must move exist:
  - lm05b_22889, 10:49:07, model.safetensors a63d58ba6ac72e16;
  - dd530m_step32500, 10:33:39, model.safetensors f117d4a68219d5a4.
  - No `.before_1715` exists yet, so `mv -n` plus the follow-up test work.
- The queue names the key as precheck_0900.py and run_cloze_0900.sh do.
- Both hash the folder without verify_0900.json, so a pre-check made after the export check is valid.

**Deletion is safe.**
- `rm -rf` reaches only the seven hard-coded folders.
- Each is refused at the model's start if it already exists, so only folders this lane made can be deleted.
- Deletion happens only after a run with rc 0, after the records are copied and compared with cmp, and after the model.pt check. A failure keeps the folder and stops the lane.
- The criterion pair's folders (exports/lm05b_28612, which the ModelScope upload uses, and dd300m_step45787) and its outputs are never touched.

**The other standing rules hold:**
- Every heavy CPU step (export, conversion, export check, pre-check) takes one shared lock. With the contamination scan that makes at most two heavy CPU jobs.
- The compute-apps list is saved before every GPU step, and run_cloze_0900.sh adds NAME.gpu.txt.
- No record is overwritten: new names carry _1715, and both the pre-check and the export check refuse an existing output.

**The model list matches 10:45 item (5):** 22889, avg_last4, the arms A, B and A_rep at 23289, Pythia-410M step143000, step19000 and step14000 (main/ tokenizer), and DataDecide-530M step32500 and step57776. open-sci-ref is not run.

**The disk rules match 10:45 item (11):**
- A 6 GiB wait before each export or conversion, against the exporter's 5.5 GiB and the run's 3 GiB.
- The records are copied, and model.pt is checked against the export record.
- The 22889 export and the DD530-32500 conversion are made again, as 10:59 noted.

### Minor

**q1. The free-space check is not held under the lock (L91, L117 against L51).**
- Both lanes can pass `wait_disk` before either writes; one of them then exports or converts after the other.
- The exporter re-checks 5.5 GiB itself. check_1415_ddconv.py does not check at all, and writes about 2.4 GB with no `.tmp` (its L175-180).
- A DD conversion right after a lane-A export could leave less than the 3 GiB run floor. The run would then refuse, the folder stays, and the lane stops. It would not damage anything, but it would cost the lane.
- Fix: check the free space again inside the locked command, for example `heavy bash -c '[ "$(df …)" -ge $NEED ] && exec …'`.

**q2. A disk timeout idles the GPU for hours (L40, L91, L117, L143-147).**
- After 90 minutes `wait_disk` returns 1. LEFT is empty, so the lane goes on to the next model and waits another 90 minutes.
- Lane A could idle GPU 0 for up to 7.5 h, lane B for 3 h.
- Fix: stop the lane on a disk timeout.

**q3. Samples are gzipped before their numbers are extracted (L73, L110, L129, L135).**
- 10:45 item (11) says a descriptive run's samples are gzipped "once its numbers are extracted". The BoolQ yes rate of item (6), "each model's", needs the samples.
- bootstrap_0900.py reads only `samples_*.jsonl` (its L104), so any later bootstrap of a descriptive pair would first need gunzip.
- Either extract each model's numbers (8-task and 7-task means from the results file, and the BoolQ yes rate from the samples) before gzipping, or gzip at the end of the lane.
- Disk is not the reason to hurry: the samples of one run are roughly 0.1–0.2 GB.

**q4. A failed run is later "skipped" as done (L88, L114, L133).**
- run_cloze_0900.sh writes NAME.log at the start (its `tee`). A run that starts and then fails (lm-eval rc ≠ 0, or the output check rc 4) leaves NAME.log.
- A later re-run of the lane logs "output exists, skipped" and counts the model as done; exit 0 if the rest pass.
- The first pass reports the failure correctly, so this matters only on a re-run.
- Fix: skip only if the log ends with `end NAME rc=0` after `output check: ok`; otherwise refuse that model with a clear message.

**q5. Small gaps in records and checks.**
- **Re-run logs are overwritten.** `>` truncates a model's earlier `_export_1715`, `_verify_1715`, `precheck_*_1715`, `launch_*` and `_conv_1715` logs, which would lose a failure's evidence. Use `>>`, or refuse if they exist.
- **SOURCE.json is not copied** (L127). The converter copies it into the folder, and 10:59 copied it for DD530-32500. It also stays in the download folder.
- **The source record is not checked for the DD conversions.** The queue hashes the source files but compares them with nothing. At least compare the total bytes with SOURCE.json's `bytes`.
- **A free reproducibility check is missed.** The queue could compare the new model.safetensors with the renamed pre-check's: a63d58ba6ac72e16 for 22889 and f117d4a68219d5a4 for DD530-32500. A difference is not a stop, but it is worth one log line.

**q6. Some CPU work runs outside the lock (L106, L125, L73).**
- The model.pt sha256 (2.1 GB), the source hashing (2.4 GB) and gzip all run outside the lock.
- For tens of seconds each they make a third CPU job beside the scan and the other lane's locked step.
- Wrap them in `heavy`, or accept it and say so.
- The ModelScope upload's two 2.1 GB hashes would be another short CPU job if it runs at the same time.

**q7. Order against 10:45 item (5).**
- Item (5) lists the descriptive runs after the robustness path (7).
- Each lane waits only for its own GPU's chain, so one lane's descriptive runs can overlap the other GPU's robustness run.
- This does not affect the verdict, which is fixed, or the robustness rule, which is mechanical. Say so in the entry rather than idle a GPU.

### Not verifiable by GET

- That PIDs 395839 and 395134 are the chain shells, not a child of them. If either is a child, the lane's own GPU check, and the run's, stop it with exit 3; nothing is harmed.
- The current free disk.

### Re-check of v2 (3984981bc5cdaa5f, now running), by diff against v1

**No regression found.**
- **q1:** `heavy_disk` re-checks 6 GiB under the lock (`flock … bash -c '…' _ "$R" "$NEED" cmd…`; the positional arguments are right). A refusal exits 4; LEFT stays empty, so the lane goes on.
- **q2:** `wait_disk` exits the lane.
- **q3:** gzip is gone.
- **q4:** clearer skip message.
- **q5:** `>>` logs; SOURCE.json copied when present.
- **q6:** the model.pt and source hashing run under `heavy`.
- **Arms B and A_rep in lane B** run the same lm05b path on GPU 1:
  - env_0900.sh 1 for the export check (verify_export_0900.py accepts CUDA_VISIBLE_DEVICES 1);
  - run_cloze_0900.sh's floor check expects device=cuda:0, which is what the process sees with CUDA_VISIBLE_DEVICES=1;
  - the export folders differ between lanes.
- **The two Pythia runs made by hand** with the registered script are skipped by name, as intended.
- **Lane A** started 17:29:49 with 9,671,258,112 B free (seen on the coordinator's page).

## 2. The cloze verdict and the robustness path

**Counts for item 2: 0 blocking, 1 important, 3 minor.**

### Numbers: all match

- **verdict_e28612_vs_dd300m.json** (GET 17:24:46, script 339f179e64fa29be, numpy 1.26.4):
  - 8-task mean ours 49.29337, ref 49.25920, d +0.034174;
  - 2.5% bound −0.641749, 97.5% bound +0.688208, bootstrap SD 0.342459;
  - verdict "parity";
  - bootstrap settings 10,000 resamples, blocks of 1,000, seed 0, linear, as in 10:45 (6).
- **The inputs** have the same model_args apart from `pretrained`, batch 32 and lm-eval 0.4.13, and the full item counts (5153, 1838, 10042, 1267, 2376, 1172, 1954, 3270).
- **Recomputed** (cell run_q3axzpfb5yta4643wfy4xrvwxz):
  - the means, d and the 7-task d +0.2662 match;
  - the paired analytic SE from the per-task disagreement counts is 0.3411 points, against the bootstrap SD of 0.3425;
  - d ± 1.96·SE gives −0.63 to +0.70, against the percentile −0.64 to +0.69.
- **The per-task diffs and BoolQ yes rates** (0.868, 0.850) are as in the log.
- **REPORT 13.3** (3a59309a19b42b54) matches:
  - the table, 4 tasks up and 4 down, 7-task +0.27;
  - openbookqa acc_norm 36.8 and 33.6, and the floor lines (chunk 41,940, a multiple of 18; recurrent 0; clamped 26,708,276, "约 2,671 万"), all as in decisions.md L249.
- **Robustness**, from robust_1700_extract.json (a254878701bdf952), recomputed by hand from its per-task values:
  - wrapper 8-task means: ours 48.9286 (bf16 autocast), DD300 49.4073 (bf16), d −0.4787;
  - largest path differences per task: arc_easy 1.73 points, winogrande 1.50, boolq 1.41. That matches REPORT 13.3's "winogrande, arc_easy, boolq".
  - Text BPB matches: 0.8283 against 0.8265 and so on.
  - Band logic per 10:45 (7): the CLI band is ≥ 0, the wrapper band is [−1, 0), so they differ and "parity is not robust to the prefix and precision" is the registered statement.

### Important

**v1. The wording must say this is same-token parity, not same-compute parity.**
- **The user's framing.** Framing (c) was worded on 12-28 16:01 as "same-compute English parity or near parity" (decisions.md L159). Its primary reference, DataDecide-300M, is same token count (L162), not same compute.
- **The compute gap.** By 6 × non-embedding parameters × tokens, ours is 8.29e19 and DataDecide-300M's is 4.83e19: about 1.71×.
  - DataDecide-300M: 268,469,248 non-embedding parameters (its config.json, GET 17:32:14; total 371,491,840, equal to its check file) × 30.0B tokens.
  - Ours: 460,364,608 × 30.0B tokens.
  - Arithmetic in cell run_khfsjpx66zde6e5rwz888fcwnj.
- **The compute-matched reference** is DataDecide-530M step32500 (10:45 (5)), which is descriptive, mid-schedule, and only now queued.
- **Where it is missing.** 13.4 says the compute relation (REPORT.md:316). Neither 13.3's limitation line (REPORT.md:290) nor the proposed verdict wording says it.
- **Why it matters.** The charter's goal is "同算力下质量领先" (REPORT.md:113). A reader of "parity" under framing (c) will take it as same-compute parity.
- **Suggested addition:** "DataDecide-300M 参数更少（非嵌入约 2.7 亿，对我们的 4.6 亿），按 6ND 只用了我们约 58% 的训练算力；这是同 token 数、对一个更小的全英文模型的持平，不是同算力持平。算力相当的参照 DataDecide-530M step32500 只作描述，且在计划中途（学习率未退火），结果待出。" The English share (about 14B of our 30B tokens) is a fair counterweight and can stand beside it.

### Minor

**v2. The interval wording and the single-run caveat.**
- "At this resolution the data show no difference in either direction" (the proposal) and "两者分不出高低" (REPORT.md:284) are right. Say the resolution: "differences of up to about 0.6–0.7 points either way are not excluded."
- "One DataDecide seed" should be "one run on each side": our model is a single training run too.
- Optional:
  - the mean hides per-task differences of 2–3 standard errors in both directions (lambada +1.80 ± 0.61, piqa −2.23 ± 0.84, boolq −1.59 ± 0.78);
  - both BoolQ accuracies (59.5 and 61.1) are below the dataset's always-yes rate, about 62% by its published label balance, not checked here. That supports reporting the 7-task mean beside it.

**v3. Robustness wording.**
- "近似持平在两条路径上都成立" (REPORT.md:287) should say "按点估计" on the wrapper path, which has no interval (the line already says there is none).
- The DataDecide-300M fp32 rerun via the wrapper, now running as chain_gpu1_c (REPORT.md:288 still says "排在后面"), is descriptive. It must not replace the registered bf16-against-bf16 comparison when it arrives: it changes DataDecide's precision only, while ours stays bf16 autocast.

**v4. Dates in 13.3.**
- "方法（12-31 09:40 登记…）" (REPORT.md:264): the registration is the 10:45 decision (decisions.md L192). No 12-31 09:40 entry exists.
- The criterion line (REPORT.md:266) should add the user's 12:13 confirmation (L214), as 结论 21 does.

## 3. The ablation outputs and REPORT 13.6

**Counts for item 3: 0 blocking, 1 important, 5 minor.**

### What holds

**The files and the arithmetic:**
- All five container copies hash as stated: g1_1231.md e0334dc29b2d1abf, g1_1231.csv 23bb9e7770a6ea08, support.json c41e151a3cb349cc, support.md 34d492794fa9ac16, curves 845f06f9deb92e0c.
- Reference 1.2139436, seed gap 0.0011081, threshold max(3 × gap, 0.003) = 0.0033244.
- The deltas and classes match in both tools; the last-3 threshold is 0.0041435 and the classes are unchanged.
- The compact curves at step 7630 equal the G1 table within its rounding (max 0.00005).

**Margins over the threshold:**

| Variant | Final | Last 3 |
|---|---|---|
| Value residual | 0.0050 | 0.0045 |
| ReLU² | 0.0033 | 0.0028 |
| Peri-LN | 0.0007 | 0.0002 |

**z-loss:** both pass the registered harmlessness line ("不比参照差出门槛"). The manipulation check holds for both:
- log-Z levels 13.64 and 5.46 against the smaller seed level 14.74;
- largest rises 0.112 and 0.110 against 0.201.

**Switch parameters** (GETs 17:26:51):
- sigmoid(vr_logit) is [0.8832, 0.8697] at 7630, from 0.5: init zeros at layers.py:306.
- The XSA gates at 7000 are 0.228–1.309 in block 3 and 0.269–0.860 in block 7, from 0: init zeros at layers.py:308.
- The Peri-LN offsets at 7000 run from −0.640 to 2.929 (ZeroCenteredRMSNorm, gain 1 + w); the block-7 means are 1.240 and 0.752.

**REPORT 13.6 (3a59309a19b42b54), lines 397–433:**
- the table, the throughput medians, the domain deltas of line 419 and the log-Z numbers of line 422 all match;
- the same-seed contrasts of line 425 match (cell run_jj0fsb0081hrf8rcaf809mwv48): −0.007385, −0.005744, −0.003139, −0.001555, −0.000266;
- the step-500 deltas run from −0.0102 to −0.0277, and z-loss 1e-5 is −0.0180.

### Important

**a1. Peri-LN is called "有收益" without the near-threshold caveat that was registered (REPORT.md:419, 433).**
- By G1 it is "better" (−0.0040 against 0.0033), and that classification stands as registered.
- But the margin is 0.0007 at the final step and 0.0002 on the last 3.
- All six variants share seed 1234, while the reference is seeds 1 and 2. The near-control z-loss 1e-5, same seed, sits −0.0009 below the reference, so the shared seed offset is larger than Peri-LN's margin.
- On the same-seed contrast (line 425) Peri-LN is −0.0031, inside the threshold. Its English-domain delta is +0.0003.
- The registered limitation says near-threshold differences of a single seed are not conclusive (REPORT.md:392).
- Suggest: in line 433 group Peri-LN apart: "超出门槛只有 0.0007，小于 6 个变体共有的种子偏移（约 0.0009），同种子对照 −0.0031 在门槛以内；按事先写明的局限不算定论". Keep Value residual and ReLU², which stay beyond the threshold on the same-seed contrast. Line 425's "顺序与 G1 相同" can add that Peri-LN falls inside the threshold there.
- The coordinator's planned classification text needs the same note.

### Minor

**a2. The planned item-3 wording "neither z-loss row clears the threshold" misreads the z-loss line.**
- For z-loss the registered line is harmlessness, not a gain.
- REPORT 13.6 applies it correctly ("两组都无害", lines 422 and 432), so keep that wording, not the planned one.

**a3. "The seeds reproduce the 12-25 runs within 0.0002" (planned wording).** The second difference is +0.00021. REPORT.md:397 and 423 give the exact values, and 结论 23 says "不到 0.0003". Use those.

**a4. "其余差在 0.6% 以内" (REPORT.md:424).** XSA is −0.64% and z-loss 1e-4 is +0.63% against seed 1's median; it should read 0.7%.

**a5. "第 3 层 / 第 7 层" (REPORT.md:421) are 0-based block indices.** They are blocks.3 and blocks.7, the 4th and 8th of 8 layers and the two attention layers. Say so, or use 1-based numbering.

**a6. Two conclusions are stale (outside item 3's text).**
- 结论 23 (REPORT.md:32) still says "在补跑".
- 结论 21 (REPORT.md:30) says the criterion results come "约 18 点".

## 4. wandb: other places with the wrong pack claim

**Counts for item 4: 0 blocking, 0 important, 3 minor.**

**What holds.**
- wandb_pack_loop.sh (GET 17:27:48, 868a677c7c5349d4) packs project lm05b-ablations from `tiny_*` and `proxy_*` only (lines 25–26), so the t1231_* runs were never in that pack.
- scripts/pack_wandb_offline.sh (536dd07ce7366096), run at the end of every training run (run_train.sh:30), packs **every** offline run under /root/autodl-tmp/runs. Every project goes into one cumulative archive, /root/autodl-tmp/wandb_offline_<time>.tar.gz.
- So the per-run "[pack]" archives are cumulative and mixed-project, not per-run and not per-project.

**w1. The decision log repeats the claim in places the 17:30 correction (L248) does not name.**
- **L214 (12:20)** says "The lm05b-ablations pack follows after the ablation queue ends, so that it holds all eight runs." This is the same wrong claim.
- **L188 (07:20)** calls wandb_offline_20261231_032903.tar.gz (12,551,094 B) "the run's own wandb pack". It is the cumulative mixed archive; the clean main-project pack is lm05b_wandb_latest.
- **L199 (11:05)**, "packed by scripts/pack_wandb_offline.sh at the end of each run", is true but omits that this archive mixes projects.
- Add L214 to the correction; L188 and L199 need a clause each.

**w2. The package READMEs point to the wrong archives.**
- results README.md:33 says "打包在实例的 autodl-tmp/wandb_offline/（消融一个包、阶段 1 一个包）". The ablation pack there holds only the 12-25 tiny runs; the 12-31 runs are only in lm05b-ablations-1231_wandb.tar.gz. Name the three packs.
- README.md:24 should say which folder patterns the loop packs.
- The code README (lm05b_hybrid_pretrain/README.md:198) and pack_wandb_offline.sh:3 tell the user to sync the cumulative archive with `--project lm05b`. That would file the tiny and t1231 ablation runs under the main project. Point to the per-project packs instead.

**w3. Corrections to my own records (both in agents/redteam/ of the package).**
- **rt_check_1110.md:135 (M4):** I recommended "the pack loop's per-project archive … with `wandb sync --project lm05b-ablations`" without checking that the loop's patterns do not match `t1231_*`. That is where the wrong claim began.
- **rt_check_1530.md:272:** I wrote "Each run packs its own offline wandb logs when it ends". That is wrong: the per-run archive is cumulative and mixed-project, as rt_check_1110.md:101 and :134 had said correctly. Its conclusion still held: a pack made before about 16:45 held round 4 only in part. The 15:50 note (L235) took the wrong wording from that record.
- These corrections should travel with the package.

## Counts (all items)

**0 blocking, 2 important (v1, a1), 18 minor (q1–q7, v2–v4, a2–a6, w1–w3).**

## Reads

All reads went through `getn` with cache no-store, 73 in all (43 returned 200 and 30 returned 404, the 404s being expected absences). Times are +08, taken when each GET was issued; paths are relative to `/root/autodl-tmp/`.

| Time | Format | Status | Characters | Path |
|---|---|---|---:|---|
| 17:18:21 | text | 200 | 8978 | lm05b_agents/cloze_0900/run_cloze_0900.sh |
| 17:18:21 | text | 200 | 1273 | lm05b_agents/cloze_0900/env_0900.sh |
| 17:18:21 | text | 200 | 5769 | lm05b_agents/cloze_0900/precheck_0900.py |
| 17:18:21 | text | 200 | 7082 | lm05b_agents/cloze_0900/export_floor_0900.py |
| 17:18:21 | text | 200 | 11703 | lm05b_agents/check_1415_ddconv.py |
| 17:18:22 | text | 200 | 13213 | lm05b_agents/cloze_0900/bootstrap_0900.py |
| 17:19:06 | text | 200 | 16297 | lm05b_agents/cloze_0900/verify_export_0900.py |
| 17:20:10–17:20:11 | text | 404 ×8 | 12 | exports/{lm05b_22889, lm05b_22889.tmp, dd530m_step32500, dd530m_step57776, lm05b_avg_last4, lm05b_ab_A_23289, lm05b_ab_B_23289, lm05b_ab_A_rep_23289}/(lm05b_export.json or config.json) |
| 17:20:11–17:20:13 | text | 200 ×10 | 0–3650 | runs/{a800x2_s1/ckpt/step_00022889, a800x2_anneal/avg_last4, a800x2_ab_A, ab_B, ab_A_rep /ckpt/step_00023289}/{meta.json, DONE} |
| 17:20:13–17:20:14 | text | 200 ×4 | 396–570 | models/pythia-410m/{step143000, step19000, step14000}/config.json, main/tokenizer_config.json |
| 17:20:14 | text | 200 ×4 | 204–1278 | models/refs/datadecide-fwedu-530m_{step32500, step57776}/{config.json, SOURCE.json} |
| 17:20:14 | text | 200 | 397 | lm05b_env.sh |
| 17:20:47 | text | 200 ×3 | 2297–2299 | eval/cloze_0900/records/precheck__root_autodl-tmp_models_pythia-410m_{step143000, step19000, step14000}.json |
| 17:20:47–17:20:49 | text | 200 ×2, 404 ×12 | 12–2291 | eval/cloze_0900/records/precheck__root_autodl-tmp_exports_{lm05b_22889, dd530m_step32500 (200); their .before_1715 and the other five folders' files and .before_1715 (404)} |
| 17:20:49–17:20:50 | text | 404 ×10 | 12 | eval/cloze_0900/{e22889, eavg4, eA23289, eB23289, eArep23289, pythia410m_step143000, pythia410m_step19000, pythia410m_step14000, dd530m_step32500, dd530m_step57776}.log |
| 17:23:25 | text | 200 | 2044 | envs/lm05b/bin/activate |
| 17:24:46 | text | 200 | 5355 | eval/cloze_0900/records/verdict_e28612_vs_dd300m.json |
| 17:24:46 | text | 200 | 685 | eval/cloze_0900/records/verdict_e28612_vs_dd300m.log |
| 17:26:51–17:26:52 | text | 200 ×6 | 682–135290 | lm05b_agents/abl_1231/records/switch_t1231_{a4_value_residual_step00001000, _step00007000, _step00007630, a6_xsa_step00001000, _step00007000, a5_peri_ln_step00007000}.json |
| 17:27:48 | text | 200 | 1343 | lm05b_agents/wandb_pack_loop.sh |
| 17:30:22 | text | 200 | 418320 | lm05b_agents/decisions.md (utf-8 sha16 ec8438131216fe5c, 253 lines) |
| 17:32:14 | text | 200 | 730 | exports/dd300m_step45787/config.json |
