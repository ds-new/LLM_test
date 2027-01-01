# Red team check 2027-01-01: loop option, loop ablations, generation test, package code

Standing red team, task rt0101, prefix `rt0101_`. Start 16:25:00 +08, end 16:46:54 +08.

Part 1, which gates the GPU runs, is in rt_check_0101_part1.md:
- 2 blocking, 3 important, 5 minor, all adopted;
- the 16:39 re-check of the v2 files and the v1b run found 0 blocking.

This file holds parts 2 and 3, the watcher added to part 2, and the state of the gate.

Rules as before:
- Container files under /home/claude/loop0101/ and /home/claude/upload_pkg_v2/ were read only.
- The instance was read by GET through `getn` (cache no-store) only. The reads are listed at the end.
- No writes, no terminal input, no `sh2`, `put` or `getf`. My only globals are `rt0101_*`, in the script context.

## Gate state (16:43)

- records/verify_off_0101b.json (0baa3a3a4b162b83, GET 16:43:02): ok = true, 30 checks, 0 failed.
  - skip_main was false, so both 24-layer configs ran; the torch was 2.9.0+cu128.
  - The instance verification therefore passes: part A bit for bit for 7 configs, and all of part B.
  - The loop patch (config 7723c7877cd9e18e, model 039967d280420bd3, flops 34fe0b6808953bdb) may go into the repo. check_abl_0101.py v2 then pins those three hashes.

## Counts (parts 2 and 3)

**Part 2 (generation test and watcher): 0 blocking, 3 important, 6 minor.**
**Part 3 (package code): 0 blocking, 2 important, 4 minor.**

## Part 2: gen_0101.py (2fa7aa35fece8c25, container) and watch_switch_0101.py (02c2d1b0a30c1064)

### Important

**G-I1. The watcher will probably lose the final-step gates. Fix abl_0101.sh before the GPU 0 worker starts.** (Sent at 16:43.)
- **Evidence: the 12-31 run of the same watcher.**
  - records/watch_switch_1231.log (38620a00d8abac0e, GET 16:43:02) has step 7630 only for t1231_a4_value_residual. t1231_a5_peri_ln and t1231_a6_xsa end at step 7000, and there is no "missed" line.
  - The watcher never saw their final checkpoints. This is also why REPORT 13.6 quotes XSA and Peri-LN at step 7000.
- **Cause.** abl_0101.sh writes runs/<run>/DONE and runs `rm -rf "$dir/ckpt"` right after run_train.sh returns. So the final step folder and its DONE marker often live for less than one 10 s poll, plus the reads of the other run.
- **The diff itself is fine.** watch_switch_0101.py is watch_switch_1231.py (f99c7eef253fa02c) changed exactly as ws.diff says.
  - The suffix "loop_gate" matches: `self.loop_gate` is a top-level LM parameter, so its state-dict key is `loop_gate`, or `_orig_mod.loop_gate`, which the watcher strips.
  - The per-pass summary is right for shape [loop_count − 1, d_model].
  - Output is write-once.
- **Fix.** Don't edit abl_0101.sh while its worker runs: bash reads the script as it executes.
  - In abl_0101.sh, between `date +%FT%T > "$dir/DONE"` and `rm -rf "$dir/ckpt"`, add `CUDA_VISIBLE_DEVICES= python -I "$HERE/watch_switch_0101.py" --once --runs "$run"` for the l1_ and l2_ runs. It reads every completed checkpoint not yet copied, and is write-once.
  - Or keep those two runs' ckpt/ and delete it by hand once gate_<run>_step00007630.json exists.

**G-I2. 'answer in first line' is a substring test and misreads short answers.**
- gen_0101.py tests `expect.lower() in first.lower()`, where `first = text.strip().split('\n')[0]`.
- **False "yes".**
  - "4" (m2) matches any 4: "x = 14", "4x", "40".
  - "6" (r1) matches "16" or "60".
  - "14" (r2) matches "2014".
  - "180" (m1, m4) matches "1800".
- **False "no".** The answer is on line 2, e.g. "Solution:" followed by "2x = 8" and then "x = 4".
- The docstring calls it "a description, not a score". But the report will quote a yes or no per prompt, and a false yes overstates the model.
- **Fix.**
  - Match the number with digit boundaries (e.g. `(?<![\d.])4(?![\d.])`).
  - Also record the first number in the continuation.
  - Keep the text beside every yes or no (the JSON already has it), and let the report read the texts.
- All 8 expected answers are right: Paris; moon; 60 × 3 = 180; x = 4; 345 + 278 = 623; 12 × 15 = 180; 3 + 5 − 2 = 6; b = 7, a = 14.

**G-I3. "那几个例子": the reading is a sound default, but it is a guess about a specific request.**
- The search is right. The only example prompt in the project files is the model card's 光合作用是: it is in agents/modelscope_1605/README.md, in the card's v1, and in the docstring of lm05b/eval/generate.py. Neither REPORT.md nor decisions.md has any other example.
- The registered set of 16 starts with it. It covers Chinese, English web and wiki-style (en4, zh4), math, code and two short reasoning items, and gives checkable answers where a base model can be checked.
- But the user said which examples ("那几个例子"), as if they had named them. So:
  1. **Ask the user** in one line which examples they meant, while the tiny runs train. If they name others, run those as a registered addendum. This is cheap: the test takes a few minutes.
  2. **Also run the card's own snippet exactly as written.** That is CPU, float32, greedy, `use_cache=False`, `max_new_tokens=64`, on 光合作用是.
     - It is literally "the example" a ModelScope user runs.
     - It takes the torch reference path of GDN on the CPU, while gen_0101.py runs on cuda:0, where the floor code uses fla ("fla on CUDA, the torch reference on CPU", modeling_lm05b_floor.py line 13). Greedy continuations can part between the two.
     - About 64 forward passes of about 70 tokens on 3 CPU threads at nice 19: a minute or two.

### Minor

**G-m1. The --ref path.** You already noted this.
- The docstring's `--ref /root/autodl-tmp/models/pythia-410m` is the parent folder; the weights are in models/pythia-410m/main (decisions.md names main/tokenizer.json and step143000).
- Record which revision main is (it should be the final step143000).
- With the wrong path, the script still writes its outputs, reports a "reference load" failure and exits 1.

**G-m2. "Nothing can change any file but its two outputs" is true for project files only.**
- trust_remote_code copies the modeling files into HF_HOME/modules/transformers_modules/ and writes __pycache__ there. HF_HOME is on the data disk, through env_0900.sh.
- CUDA may write ~/.nv/ComputeCache on the system disk.
- --out and --md are opened with 'x' and never overwritten, and the export folder is only read.
- Say "no project file" in the record.

**G-m3. Pythia is not a comparable reference on the Chinese prompts.** Pythia-410M is an English-only model (the Pile), so its zh1–zh4 and m4 continuations say little. Label them that way in the report.

**G-m4. The watcher's deadline is fixed at 2027-01-01 23:30.**
- At 12-31 speeds (1000 steps in about 11 minutes for the base; REPORT 13.6 gives 204,664 tok/s), GPU 0's l2 + l1 take about 3.2 h. The deadline holds if l2 starts before about 20:00 (3.2 h plus margin for the evaluations).
- Check the expected end of l1 when the watcher starts, or give the deadline relative to the start (e.g. +6 h).

**G-m5. Scheduling under specs v2.**
- GPU 1 now runs l3 and then l0, about 2.6 h, so gen_0101.py (GPU 1) fits either before the workers start or after l0 ends.
- Now that the gen pattern is out of the worker's check (I1), running gen on GPU 1 while GPU 0 trains l1 is fine. Its own idle-GPU check guards GPU 1.

**G-m6. 100 new tokens against the card's 64.** Say in the report that gen_0101.py uses 100 new tokens while the card uses 64, so a reader does not compare them as one setting.

Also verified (no finding):
- **Export check.** Every file must match lm05b_export.json, and the only extra files allowed are lm05b_export.json and verify_0900.json.
- **Environment.** The script refuses unless it was started through env_0900.sh:
  - env -i with TMPDIR, HF_HOME and TRITON_CACHE_DIR on the data disk;
  - offline, with TF32 off;
  - `python -I`.
- **GPU and tokens.** The GPU is checked idle by UUID and by mem_get_info. EOS = 0 is enforced. The input is EOS first, then tokens without specials, as in training and on the card.
- **Generation modes.**
  - Greedy without cache is the path checked in verify_0900.
  - Greedy with cache is reported as the prefix it shares with greedy. The card's default path is this one, if a user drops `use_cache=False`.
  - The sample uses T 0.7, top-p 0.9 and seed 1234 + index, without cache.
- **The prompts** are registered in the script before any output.

## Part 3: the package's lm05b_hybrid_pretrain/ against the instance's training code

Reproduced from cmp/inst_sha.txt and cmp/pkg_sha.txt, 92 files each: **20 differences**, not 19.

| Group | Count | Files |
|---|---|---|
| Changed, instance newer (take the instance's) | 9 | config.py, data/loader.py, model/gdn.py, train.py, scripts/launch_stage1.sh, scripts/run_train.sh, tests/test_train_e2e.py, configs/train/a800x2_anneal.yaml, configs/train/long_ctx.yaml |
| On the instance only (add) | 4 | configs/data/anneal_ab_Arep.yaml, configs/data/anneal_ab_B.yaml, configs/train/a800x2_anneal_ab_v2.yaml, tests/test_v31.py |
| Changed, package newer (keep the package's) | 3 | README.md, scripts/pack_wandb_offline.sh, tests/test_fetch.py |
| In the package only (keep) | 4 | README_en.md, docs/训练方案.docx, docs/训练方案.pdf, docs/预训练近期进展综述.md |

Which side is newer comes from the instance mtimes in terminal 2's listing and the package's own mtimes:
- **Instance newer.** On the instance, train.py, gdn.py and loader.py are 12-28 14:51 and run_train.sh is 12-29 21:52. The package has train.py at 12-25 16:41 and run_train.sh at 12-25 14:43.
- **Package newer.**
  - README.md: the instance's is 10,271 B from 12-25 17:57 (GET 16:44:05, English, first version); the package's is 20,611 B from 12-31 18:55.
  - pack_wandb_offline.sh: the instance's is from 12-24 21:21; the package's is from 12-31 18:55, with the same 14 code lines and a corrected note.
  - test_fetch.py: the instance's is 14,391 B (GET 16:44:05) and lacks test_parallel_files_give_the_same_shards and test_download_batch_runs_files_at_once_in_order; data/fetch.py is the same on both sides.

### Important

**P-I1. Don't copy "the instance versions" wholesale: three files would go backwards.**
- Take the 9 changed files and the 4 instance-only files. Keep the package's README.md, pack_wandb_offline.sh and test_fetch.py, and its 4 package-only files.
- Then add the loop option, if it stays in the repo: model.py 039967d280420bd3 and flops.py 34fe0b6808953bdb, with config.py as 7723c7877cd9e18e instead of 915b43eef8b31e5a.
- That is 13 files from the instance side and 2 more for the loop: **15 files changed or added** in lm05b_hybrid_pretrain/.

**P-I2. Say plainly what the package's code was, and what has to change with it.**
- **What the 12-31 package had.** Its lm05b_hybrid_pretrain/ holds a mix from 12-25 to 12-27: train.py 12-25 16:41 (12,265 B, against 24,943 B on the instance), gdn.py and config.py 12-27 01:46.
  - It does have the decay options: gdn_a_max and gdn_g_floor in config.py lines 74–76 and gdn.py lines 252 and 290–298, and the z-loss in train.py lines 155–156.
  - It lacks everything from 12-27 08:00 onwards:
    - the v3.1 fields (qk_gain_wd, allow_config_change, gdn_stats_interval, source_loss_interval: no hits in config.py or train.py);
    - the resume config check (no config_changes or _write_status in train.py);
    - run_train.sh's status-file exit codes 3 and 4 (no LM05B_STATUS_FILE);
    - the 12-28 versions of gdn.py, train.py and loader.py.
  - Yet REPORT.md line 6 ("代码：lm05b_hybrid_pretrain/") and the ModelScope card (agents/modelscope_1605/README.md line 113: "代码和完整实验报告将发布在 GitHub 仓库 ds-new/LLM_test（lm05b_hybrid_pretrain）") point readers there as the code of the model.
- **The v3 note.** It should say:
  - that this folder now holds the code that trained step 28612 (the instance's repo as of 12-29 22:39), plus the 01-01 loop option, off by default;
  - that the 12-31 upload had code from 12-25 to 12-27, from before the patch deployed at 12-27 08:05 and before v3.1;
  - with the hashes.
- **Also follow:**
  - Re-run the CPU tests on the v3 tree before packaging. README.md lines 17, 45 and 194 say "CPU 104 项", and test_v31.py is new.
  - Update README.md and README_en.md for the new configs (anneal_ab_*, a800x2_anneal_ab_v2) and for the patch and loop options.
  - Run the usual privacy scan over the 15 files.

### Minor

**P-m1. v3 needs nothing from the instance.** All 13 instance-side versions are already in the package, with matching hashes:
- config.py, loader.py, gdn.py, train.py, launch_stage1.sh, run_train.sh, test_train_e2e.py, test_v31.py and long_ctx.yaml under agents/patch_v31/tree/;
- a800x2_anneal.yaml under agents/relay_v2/r12/;
- the three anneal A/B configs under agents/relay_v2/configs/.
The loop files are in /home/claude/loop0101/repo_mod_inst/. So v3 can be assembled in the container, which also suits the shutdown.

**P-m2. Keep the instance's .bak files out.** Terminal 2's listing shows lm05b/eval/proxy_metrics.py.bak_1756, scripts/eval_model.sh.bak_* and tests/test_eval_text.py.bak_*. inst_sha.txt leaves them out, and it should stay that way. Their live files are the same on both sides.

**P-m3. Say where each version is recorded.** In the code README, note that lm05b_hybrid_pretrain/ now equals agents/patch_v31/tree plus the loop option, so readers can see when each version was deployed.

**P-m4. The code README's test table and file map need the new tests.** It should mention test_v31.py and the loop checks (verify_off_0101b.py, with its 30 checks, in agents/abl_0101/).

## Reads since part 1's list (instance, GET through getn, cache no-store)

| Time | Path (under /root) | Result |
|---|---|---|
| 16:39:24 | autodl-tmp/lm05b_agents/abl_0101/abl_0101.sh | 090e3123fc53b8ca |
| 16:39:24 | …/abl_0101/check_abl_0101.py | f18bf4ee85fa4108 |
| 16:39:24 | …/abl_0101/specs_0101.txt | 315bc9bb7eabbe3a |
| 16:39:24 | …/abl_0101/verify_off_0101b.py | de5cc4c46c0e40d5 |
| 16:39:24 | …/abl_0101/records/verify_off_0101b.log | bc5f3ecc45cc9a89 |
| 16:39:24 | …/abl_0101/records/verify_off_0101b.json | 404 |
| 16:39:24 | autodl-tmp/lm05b/lm05b/config.py | 915b43eef8b31e5a |
| 16:39:24 | autodl-tmp/lm05b/lm05b/model/model.py | 074023a79c10a794 |
| 16:39:25 | autodl-tmp/lm05b/lm05b/tools/flops.py | a9483cb5ad734083 |
| 16:43:01 | …/abl_0101/watch_switch_0101.py | 02c2d1b0a30c1064 |
| 16:43:02 | autodl-tmp/lm05b_agents/abl_1231/records/watch_switch_1231.log | 38620a00d8abac0e |
| 16:43:02 | …/abl_0101/records/verify_off_0101b.json | 0baa3a3a4b162b83 |
| 16:44:05 | autodl-tmp/lm05b/tests/test_fetch.py | 283d845101279cba |
| 16:44:05 | autodl-tmp/lm05b/README.md | d1ad51267b6f6cf4 |

With part 1's 25 reads, that makes 39 GETs in all. None wrote anything.
