# Runbook, 01-02 tiny mixture-of-experts comparison (after the red-team review; follow in order once the four ablations are done)

Pass conditions are in brackets. Any failure: stop, record it, tell the user; nothing below it runs. The repo is not
touched while any of the four ablations runs (a run that starts later would import changed code).

1. The four ablations done: both workers' "done" lines, four DONE files, a compute-apps reading saved under
   abl_0102/gpu_readings/ [both GPUs idle]. analyze_abl_0102.py to records/abl_0102_results.{json,md} (runbook_0102.md
   step 13) and the records copied to the container. Disk (rt_check_moe_0102 m3): record df of the data and system
   disks and du -sh of runs/t0102_gdn2/ckpt and runs/t0102_kda/ckpt. [data disk free >= 4 x 1.4 x the gdn2
   checkpoint's size + 2 GB (two runs, each briefly holding two checkpoints of up to 1.4x gdn2's size while one is
   written); system disk >= 1 GB]
2. Back up the six current files (the Gated DeltaNet-2 code) to lm05b_agents/abl_0102/superseded_code_moe/ and check
   their hashes: config.py 691b504f5cbfabae, model/layers.py 8d2a521e3767ca46, model/model.py 1cd21402562b4652,
   tools/flops.py 1bfa72a83883068c, tests/test_model.py cb0204e978d54e3c, tests/test_gpu.py 60e7ac79698d076d. [all equal]
3. command -v patch (m2; GNU patch 2.7.6 was there on 01-02 morning; if missing, upload the six new files by the halves
   rule instead). Upload moe_0102.diff into lm05b_agents/abl_0102/ in parts (each part's hash checked, then the whole
   file's) and apply it in /root/autodl-tmp/lm05b with GNU patch -p0 --dry-run, then -p0 --no-backup-if-mismatch;
   check the six new hashes (listed in the registration draft). [all equal, no .orig or .rej files]
4. Upload abl_moe_0102.sh, specs_moe_0102.txt, check_moe_0102.py, smoke_moe_0102.py, analyze_moe_0102.py and
   verify_off_moe_0102.py into lm05b_agents/abl_0102/ by the halves rule; hashes as in the container. check_moe_0102.py's
   PINNED hashes are the six new files' (filled in before upload).
5. Full pytest with the venv python on GPU 0, nice 19, 3 threads: pytest -q -rA tests/ > records/pytest_moe_0102.log
   (m1: -rA lists every test's outcome). [no failure; the skip list equal to the morning's instance run
   (records/pytest_0102.log: none); the collection is the morning's 145 on the instance plus the 17 new ones, 162 (the
   container's copy collects 147 + 17 = 164, its tests/test_fetch.py having two tests more); PASSED for
   test_moe_compiled_matches_eager_and_bf16_step and the GDN, KDA and two GDN-2 kernel tests]
6. verify_off_moe_0102.py against the Gated DeltaNet-2 tree (lm05b/ and configs/ copied to
   /root/autodl-tmp/tmp/lm05b_gdn2_0102 with the six files from superseded_code_moe/ put back), PYTHONPATH unset,
   CPU only. [RESULT identical: default, kda and gdn2 models bit-identical in state, logits, training loss sums and
   gradients]
7. smoke_moe_0102.py on GPU 0: moe dense3 base > records/smoke_moe_0102.json. [every JSON line ok; moe's
   moe_aux_per_token_first_last finite and in 0.10-0.14 (m4: the z term depends on the router's logit scale); moe's
   tokens/s reported beside base's] Expected ends (m4): for each run 1e9 tokens / (its smoke tokens/s x the ratio of
   base's training tokens/s to base's smoke tokens/s) plus about 5 minutes of evaluations; if moe's or dense3's end is
   clearly past the 2-hour estimate given to the user at 12:16, tell them the new end and the shutdown time before the
   launch.
8. check_moe_0102.py > records/check_moe_0102.json [0 problems: 2 lines, one per GPU, dense3's parameters within 0.1%
   of moe's, moe's FLOPs within 0.1% of the base's]; ABL_DRY=1 bash abl_moe_0102.sh 0 and 1 [the two command lines].
9. Append the MoE registration (dec_0102_moe_register_draft.md, filled in) to decisions.md on both sides by the halves
   rule. [decisions.md hash-identical]
10. Start the GPU 0 worker (moe), then GPU 1 (dense3) about 60 s later; check both start lines (hashes, layers.py,
    fla) and the first training lines (moe compiles with graph breaks around the routed part; tokens/s). Schedule
    checks (send_later) for the expected ends. At each check: train loss, grad norm, non-finite or skipped steps, and
    for moe the diagnostics pass's moe_train_share_max / min per layer (steps 1000, 2000, ...). A moe run that fails
    or collapses its routing is a registered result, not something to fix and rerun.
11. After the runs: analyze_moe_0102.py to records/moe_0102_results.{json,md}; the figure; the report section; the
    wandb offline pack for all six runs (the download to the user's Downloads waits for their yes); the GitHub package
    and push commands; then the shutdown (user 11:57 and 12:10: after the runs and the report).
