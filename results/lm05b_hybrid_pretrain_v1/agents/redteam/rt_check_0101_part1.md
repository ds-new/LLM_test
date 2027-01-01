# Red team check 2027-01-01, part 1: loop option, loop ablations (gates the GPU runs)

Standing red team, task rt0101, prefix `rt0101_`. Started 16:25:00 +08; part 1 written at 16:35:58 +08.

How this was done:
- Container files under /home/claude/loop0101/ and /home/claude/upload_pkg_v2/ were read only.
- The instance was read only by GET through `getn` (cache no-store). 25 reads, listed at the end with their times.
  - No writes, no terminal input, no `sh2`, `put` or `getf`.
  - My only globals are `rt0101_*`, in the script context. Nothing was set on the page.
  - Hashes were computed in the page with crypto.subtle on the exact bytes (base64 format).
- The coordinator's terminal 2 was visible in the page screenshots. I only looked at it and typed nothing.

## Counts (part 1)

**2 blocking, 3 important, 5 minor.**

The model change is correct, and with the option off it changes nothing. On the instance, with the right trees, part A passes bit for bit for all 5 tiny configs.

The GPU runs must not start yet, for two reasons:
- The instance verification failed, and the failure probably filled the system disk.
- abl_0101.sh would put the compile caches on that disk.

## Blocking

**B1. The instance verification failed, part B never ran, and the system disk is probably full.**
- **Evidence.**
  - records/verify_off_0101.log (8ef553a49b5ffad6, GET 16:33:07): "PASS A" for tiny_base, tiny_value_residual, tiny_peri_ln, tiny_xsa and tiny_relu2.
    - The torch was 2.9.0+cu128.
    - The files were /root/autodl-tmp/lm05b/lm05b/model/model.py against abl_0101/tree_mod/lm05b/model/model.py, the right pair.
  - The next line is "child failed (/root/autodl-tmp/lm05b, configs/model/main_hybrid.yaml, [])". torch.save reports "file write failed" at "unexpected pos 4026637760".
  - Terminal 2 shows "[1]+ Exit 1 … verify_off_0101.py --orig /root/autodl-tmp/lm05b --mod …/abl_0101/tree_mod --tb 256 …".
  - records/verify_off_0101.json does not exist (404 at 16:30:09), so part B (loop mechanics on the instance code) never ran there.
- **Cause.**
  - The child saves every parameter and every gradient (verify_off_0101.py line 77). For the 24-layer model that is about 0.53 B × 4 B × 2 ≈ 4.3 GB per file, and two files are needed (orig and mod).
  - They go to tempfile.mkdtemp() (line 143), which is /tmp on the system disk, because lm05b_env.sh sets no TMPDIR.
  - The last watchdog reading (status.json, time 2026-12-31 19:32:40, GET 16:33:40) gives "/" 4.0 GB free (87.5% used) and the data disk 9.7 GB free.
  - The write stopped at 4.03 GB, which is the system disk's free space.
  - The parent raised without removing its temp folder (the removal at lines 172–173 is only reached after a successful load). So a partial file of about 4 GB is probably still in /tmp/verify_off_0101_*/, and the system disk is full.
- **Consequences while the disk is full.** Everything that writes to /tmp or ~ fails:
  - the compile caches of the runs (B2);
  - `mktemp -d` in scripts/pack_wandb_offline.sh, which run_train.sh calls after every run and which then fails silently because of `|| true`;
  - JupyterLab's own files.
- **Fix, before any GPU run.**
  1. Remove /tmp/verify_off_0101_*/ and check `df -h / /root/autodl-tmp`.
  2. Re-run the verification with `source /root/autodl-tmp/lm05b_env.sh` and `TMPDIR=/root/autodl-tmp/tmp`. `--skip-main` is enough to gate the tiny runs: it covers part A for the 5 tiny configs and all of part B, the only configs these runs use.
  3. Before the patched repo is used for any 24-layer work (export, evaluation, further training), run the two 24-layer configs with a child that saves a sha256 per tensor instead of the tensors. That is a few KB, and for the same dtype and shape it is as strict as torch.equal. Otherwise about 9 GB is needed free on the data disk, which had 9.7 GB free at 12-31 19:32, too tight.

**B2. abl_0101.sh drops the cache settings the 12-31 workers had, so the compile caches would go to the system disk.**
- **Evidence.**
  - lm05b_env.sh (6f860fc1272557b5, GET 16:33:40) activates the venv and also sets TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR to /root/autodl-tmp/cache/…, plus HF_HOME, MODELSCOPE_CACHE, PYTHONPATH and TOKENIZERS_PARALLELISM.
  - abl_0101.sh lines 32–33 replace "the terminal had the venv active" with `export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH` only.
  - tiny.yaml line 16 has `compile: true`, and train.py (instance bc5f138b2b11ead7, lines 266–267) calls `model.compile_blocks()`.
  - So Inductor would write to /tmp/torchinductor_root and Triton (fla and Inductor kernels) to ~/.triton/cache, both on the system disk. The project keeps caches off that disk on purpose: env_setup.sh says "the AutoDL system disk is 30 GB and usually nearly full".
- With the disk full (B1), the runs crash at compile. run_train.sh then retries twice and the worker moves on, so all three lines fail.
- Fix:
  - replace lines 32–33 with `source /root/autodl-tmp/lm05b_env.sh`; this keeps the fla guard at lines 35–36;
  - add a free-space check on "/" (say ≥ 2 GiB) beside the data-disk check at line 67;
  - launch the verification re-run and gen_0101.py the same way.

## Important

**I1. The global generation-test check can stop the GPU 0 worker before l1.**
- abl_0101.sh line 64 refuses a run, and exits the worker with 2, while any `gen_0101` process runs, on either GPU.
- l2 (GPU 0) and l3 (GPU 1) have the same FLOPs, so they end at about the same time.
  - If gen_0101.py is started on GPU 1 when l3 ends, the GPU 0 worker reaches l1 a little later. It logs "refuse … generation process is running" and stops, and l1 never runs.
  - If gen is started before the workers, both workers refuse.
- The per-GPU compute-app check (lines 58–62) already keeps gen and training off the same GPU. The global check only runs at the start of each run, so it does not protect throughput either.
- Fix: drop `gen_010[1]` from the pattern. Otherwise, start gen only after records/worker_gpu0.log shows "start t0101_l1_loop4x2", or after all three runs.

**I2. The t0101 runs will not reach wandb by themselves, and the plan ends with a shutdown.**
- tiny.yaml logs to project lm05b-ablations, in wandb mode auto, which is offline here.
- wandb_pack_loop.sh (868a677c7c5349d4) packs only `tiny_*` and `proxy_*`. It has not been running since the reboot: status.json was last written 12-31 19:32.
- run_train.sh's post-run scripts/pack_wandb_offline.sh (536dd07ce7366096) makes one cumulative wandb_offline_<time>.tar.gz of every offline run under runs/:
  - it mixes projects;
  - its note says `--project lm05b`;
  - its `mktemp -d` is on the system disk (B1).
- The user's standing wish is that every run can be watched on wandb, with the tar.gz in ~/Downloads.
- Fix:
  - after the three runs, and before the shutdown, make a one-off pack of `runs/t0101_*/wandb/offline-run-*`, as lm05b-ablations-1231_wandb.tar.gz was made on 12-31;
  - download it to ~/Downloads;
  - give the sync line: `wandb sync --project lm05b-ablations wandb/offline-run-*`.

**I3. The reference is valid for G1, but three of the comparisons cross seeds.**
- **Valid as a G1 reference.**
  - Same model, train and data configs: tiny_hybrid, tiny, ablation_mix. Only specs_0101.txt and the run names differ from the 12-31 specs.
  - Same torch 2.9.0, venv and GPUs.
  - With the option off, the instance code gives bit-identical init, logits, loss and gradients for the tiny configs (B1's PASS lines).
  - The instance code has not changed since the 12-31 runs: config, model and flops are the unpatched hashes (GET 16:30:06). Terminal 2's listing shows the mtimes of the 19 files that differ from the package, all up to 12-29 22:39.
  - The G1 rule is the 12-31 rule: threshold max(3 × 0.0011, 0.003) = 0.0033 (analyze_abl_1231.py lines 160–162).
- **The seed problem.**
  - specs_1231.txt gives the reference seeds 1 and 2; the variants, including all three loop runs, use tiny.yaml's 1234.
  - On 12-31 every seed-1234 run was 0.010–0.028 below the reference at step 500. The near-no-op z-loss 1e-5 (seed 1234) ended 0.0009 below (REPORT 13.6).
  - So L2 vs base and L1 vs base carry a seed offset of about −0.0009. This is a quarter of the threshold, enough to move a borderline call.
- **Fix in the reading.**
  - Make L2 vs L3 the headline: it is the only pair with the same seed, the same FLOPs and the same executed pattern (GGGA × 3).
  - Read L1 and L2 also against t1231_a8_zloss (seed 1234, 1.2130), as a same-seed near-null control.
  - Say in the report which comparisons cross seeds.
- Nothing else is unfair, if each pair is labelled:
  - L2 vs base: equal parameters, about 1.3× FLOPs, so a better L2 is expected from compute alone;
  - L1 vs base: equal FLOPs, half the non-embedding parameters.
  - The out_proj init uses std/√(2 × executed blocks), which gives L2 and L3 the same scale and L1 the base's. This is consistent.

## Minor

**m1. The container evidence in the brief is for the GitHub package's code, not the instance's.**
- records_local/verify_off_container_skipmain.json has "orig": "/home/claude/upload_pkg_v2/lm05b_hybrid_pretrain" and "mod": "/home/claude/loop0101/tree_mod".
- There, config.py is ec7e4e7436614567, the package's 02316aaab60162b1 plus the loop, and gdn.py and train.py are the package's older versions.
- The instance's tree_mod is right (GET 16:30:06–08): config 7723c7877cd9e18e, model 039967d280420bd3, flops 34fe0b6808953bdb; gdn d135de36e2a4db15, train bc5f138b2b11ead7 and loader 700d1ff483b2a982, the instance's.
- Say which base each record covers.

**m2. Two latent sharp edges in the model change that don't affect these runs.**
- With value_residual on and a loop range that holds the first attention layer, pass 2 re-runs that Block(…, first_attn=True) and resets v_first (model.py lines 133–135, 202). L2's range 2..5 holds block 3, the first A, but value_residual is off in the base.
  - validate() could refuse this combination, or the docs could say what it does.
- `_resid_rms` (lines 214–215, 284) is indexed by executed position, not by physical block. These are labels only.

**m3. The 12-31 note to stagger the workers was dropped.**
- abl_1231.sh told the operator to start the GPU 1 worker about 60 s after GPU 0, as ablations_parallel.sh does. abl_0101.sh's header does not.
- Keep the stagger, so the two compiles and data loaders do not start together.

**m4. check_abl_0101.py checks that the loop keys exist, not which files are in the repo.**
- Add a refusal unless the repo's config.py, model.py and flops.py are 7723c7877cd9e18e, 039967d280420bd3 and 34fe0b6808953bdb.
- abl_0101.sh logs these hashes but does not refuse on them.

**m5. Suggestion: add l0_dense4 to complete the design at no extra wall time.**
- l0_dense4 is `n_layers=4`, no loop. It is L1's same-parameter baseline: L1 − dense4 is what the second pass buys at equal parameters.
- Without it, L1 vs base mixes two effects: fewer parameters, and weight sharing.
- It costs about half a base run, and GPU 1 is idle for about one base run anyway: GPU 0 has l2 + l1 ≈ 2.3 base-units, GPU 1 only l3 ≈ 1.3.

## Also verified (no finding)

- **The diff.**
  - Off by default, validation included.
  - block_order and the plan tags are right for the prelude, loop and coda.
  - The gates are zero at init, in AdamW's scalar group, with no decay.
  - hf_compatible is false with a loop.
  - param_breakdown counts shared blocks once, plus the gates.
  - flops_per_token counts each pass.
- **Logging and resume.**
  - train.py's MFU and its config dump use these functions (lines 272–275), so the logged MFU is right for looped runs.
  - config_changes (train.py lines 63–76) treats a field missing from an old checkpoint as its default. So resuming the main run's old checkpoints with the patched code is not refused.
- **The instance files match the container copies.** abl_0101.sh 22f7ec3c1263ae32, specs_0101.txt 2aabb76e87246052, check_abl_0101.py 9f4a97f91339f201 and verify_off_0101.py cdb2c04e1f407b57.
- **abl_0101.sh against abl_1231.sh (b7c2fa1c51039112).** The changes are exactly the ones its header lists, plus the fla guard.
- `--model_set` takes nargs `*`, so the unquoted multi-key $mset is parsed as intended.
- **Nothing has started yet.** No worker logs and no records/check_abl_0101.json (404 at 16:30:09 and 16:33:40).

## Reads (instance, GET through getn, cache no-store)

| Time | Path (under /root) | Result |
|---|---|---|
| 16:30:06 | autodl-tmp/lm05b/lm05b/config.py | 915b43eef8b31e5a |
| 16:30:06 | autodl-tmp/lm05b/lm05b/model/model.py | 074023a79c10a794 |
| 16:30:06 | autodl-tmp/lm05b/lm05b/tools/flops.py | a9483cb5ad734083 |
| 16:30:06 | autodl-tmp/lm05b_agents/abl_0101/tree_mod/lm05b/config.py | 7723c7877cd9e18e |
| 16:30:07 | …/tree_mod/lm05b/model/model.py | 039967d280420bd3 |
| 16:30:07 | …/tree_mod/lm05b/tools/flops.py | 34fe0b6808953bdb |
| 16:30:08 | …/tree_mod/lm05b/model/gdn.py | d135de36e2a4db15 |
| 16:30:08 | …/tree_mod/lm05b/train.py | bc5f138b2b11ead7 |
| 16:30:08 | …/tree_mod/lm05b/data/loader.py | 700d1ff483b2a982 |
| 16:30:08 | autodl-tmp/lm05b_agents/abl_0101/abl_0101.sh | 22f7ec3c1263ae32 |
| 16:30:08 | …/abl_0101/specs_0101.txt | 2aabb76e87246052 |
| 16:30:08 | …/abl_0101/check_abl_0101.py | 9f4a97f91339f201 |
| 16:30:09 | …/abl_0101/verify_off_0101.py | cdb2c04e1f407b57 |
| 16:30:09 | …/abl_0101/gen_0101.py | 404 |
| 16:30:09 | …/abl_0101/records/verify_off_0101.json | 404 |
| 16:30:09 | …/abl_0101/records/check_abl_0101.json | 404 |
| 16:30:09 | autodl-tmp/lm05b/scripts/run_train.sh | db5848c6c49c9d23 |
| 16:30:09 | autodl-tmp/lm05b/scripts/pack_wandb_offline.sh | 536dd07ce7366096 |
| 16:30:09 | autodl-tmp/lm05b_agents/wandb_pack_loop.sh | 868a677c7c5349d4 |
| 16:31:39 | autodl-tmp/lm05b/lm05b/train.py | bc5f138b2b11ead7 |
| 16:33:07 | …/abl_0101/records/verify_off_0101.log | 8ef553a49b5ffad6 |
| 16:33:40 | autodl-tmp/lm05b_env.sh | 6f860fc1272557b5 |
| 16:33:40 | autodl-tmp/lm05b_agents/status.json | 981d8745199ea402 (written 12-31 19:32:40) |
| 16:33:40 | …/abl_0101/records/worker_gpu0.log | 404 |
| 16:33:40 | …/abl_0101/records/worker_gpu1.log | 404 |

## Re-check of the v2 files and the v1b run (16:39, blocking only)

**Result: 0 blocking.**
- **The v2 files.**
  - abl_0101.sh 090e3123fc53b8ca, check_abl_0101.py f18bf4ee85fa4108 and specs_0101.txt 315bc9bb7eabbe3a are the same on both sides (GET 16:39:24).
  - With "16:55" put back in their header lines, they hash to the versions reviewed from v2.diff (25a332d350aeb0b0, 952396e91e976ebc, 8682f4f4b0a751cc). So the time is the only change.
  - What the fixes do:
    - B2 is fixed: `source /root/autodl-tmp/lm05b_env.sh`, and the fla guard is kept;
    - there is a new ≥ 1 GiB check on "/";
    - I1 is fixed: the gen pattern is dropped;
    - the stagger note is back;
    - the three hashes are pinned, and the check exits 1 before anything else if they differ;
    - l0_dense4 runs on GPU 1 after l3, with WANT_GPU {0: 2, 1: 2} and l0 expected unlooped.
- **verify_off_0101b.py (de5cc4c46c0e40d5, same on both sides).**
  - Each child writes per-tensor [dtype, shape, sha256 of the raw bytes] to a few KB of JSON instead of the tensors. Equal digests mean bitwise-equal tensors.
  - The check is stricter than torch.equal only for ±0.0, which cannot differ between two runs of identical code.
- **The run itself.** records/verify_off_0101b.log (bc5f3ecc45cc9a89, GET 16:39:24) shows PASS A for the 5 tiny configs. The two 24-layer configs and part B were still running, so verify_off_0101b.json does not exist yet (404).
  - The repo still has the pre-patch files (915b43eef8b31e5a, 074023a79c10a794, a9483cb5ad734083; GET 16:39:24–25), as planned. The gate stands: install the patch only after the JSON says ok, with every part B check passed.

Reads added: abl_0101.sh, check_abl_0101.py, specs_0101.txt, verify_off_0101b.py, records/verify_off_0101b.log and records/verify_off_0101b.json (404), all at 16:39:24; the repo's config.py and model.py at 16:39:24 and flops.py at 16:39:25.
