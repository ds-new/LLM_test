# Red-team brief 2027-01-01 16:35: loop option, loop ablations, generation test

Same rules as before: read only. In the container read anything under /home/claude/loop0101/ and
/home/claude/upload_pkg_v2/. On the instance, GET only through getn (cache no-store), record each read time, no
writes, no terminal, never call sh2 or put, never overwrite JT/getn/sh2/put/getf, prefixed globals only. Write your
report to /home/claude/loop0101/rt_check_0101.md (blocking / important / minor, each with file and line).

## What the user asked (01-01 15:53)
Add a transformer loop (looped depth) as a cheap tiny ablation, write it into the report; test the trained model's
real generation on "那几个例子" and write that into the report; collect the records still on the instance; shut the
instance down when everything is done. I could not find which examples "那几个例子" were (the only example prompt in
the project files is the model card's 光合作用是), so gen_0101.py uses a registered set of 16 prompts that starts
with it and covers the five training domains plus a few checkable answers. Say whether that reading is sound.

## Part 1 (urgent: it gates the GPU runs; please report this part first, in ~15 minutes)
1. The model change, default off: /home/claude/loop0101/loop_0101.diff (config.py, model/model.py, tools/flops.py).
   Base files: config.py is the INSTANCE version (915b43eef8b31e5a, reconstructed in repo_inst/ and hash-checked; the
   GitHub package still has an older 02316aaab60162b1, see part 3); model.py 074023a79c10a794 and flops.py
   a9483cb5ad734083 are the same on both sides. Modified: config.py 7723c7877cd9e18e, model.py 039967d280420bd3,
   flops.py 34fe0b6808953bdb.
   Design: blocks loop_start..loop_end-1 run loop_count times in a row with shared weights; each pass after the
   first starts with x <- x + loop_gate[k-1] * e (e = hidden state entering the loop, per-channel gate, zero at
   init, AdamW scalar group, no weight decay); out_proj init scaled by the executed block count; FLOPs count a
   looped block once per pass; hf_compatible false with a loop; validate refuses bad ranges.
2. Evidence: abl_0101/verify_off_0101.py. Container run (torch 2.8.0, tiny configs only, the 24-layer configs ran
   out of the container's 15 GB): records_local/verify_off_container_skipmain.json, 28/28 pass (part A bitwise
   equal for tiny base, value_residual, peri_ln, xsa, relu2; part B plan, FLOPs L1 = base and L2 = L3, L1 without
   injection == 8 unlooped blocks with copied weights, zero gates == no injection, gate gradient non-zero, optimizer
   step moves it, export guard, validation). The same script will run on the instance with its torch 2.9.0 and the
   two 24-layer configs before the patch goes into the repo.
3. Runs: abl_0101/specs_0101.txt (GPU 0: l2_mid4x2 then l1_loop4x2; GPU 1: l3_dense12; seed 1234 as the 12-31
   variants), abl_0101/abl_0101.sh (from abl_1231.sh; changes listed in its header; note it now puts the training
   venv first on PATH, because terminal 2 after the reboot has miniconda's python, which has no fla, and the 12-31
   train log shows GDN backend fla), abl_0101/check_abl_0101.py (CPU check before GPU time).
   Reference: G1 against the 12-31 seeds t1231_a0_base_s1/s2 (reference 1.2139, gap 0.0011, threshold 0.0033).
   Questions: is the 12-31 seed pair a valid reference for these runs (same configs, code differs only by the
   default-off option)? Is anything in the comparison design unfair (L2 vs base = same parameters, about 1.30x FLOPs;
   L2 vs L3 = same FLOPs; L1 vs base = same FLOPs, half the non-embedding parameters)?

## Part 2 (before the generation test runs on GPU 1)
abl_0101/gen_0101.py: export hash check, idle-GPU check, EOS-first prompts, greedy without cache (the checked path),
greedy with cache (shared prefix reported), one sample (T 0.7, top-p 0.9, fixed seed), Pythia-410M greedy as a
reference (models/pythia-410m/main). Check the prompt list, the registered expected answers, the 'answer in first
line' description, and that nothing in it can change any file but its two outputs.

## Part 3 (no hurry; for the report and package)
The GitHub package's lm05b_hybrid_pretrain code is older than the instance's training code: 19 files differ or are
missing (list: /home/claude/loop0101/cmp/ via join of inst_sha.txt and pkg_sha.txt), including config.py, train.py,
data/loader.py, model/gdn.py, scripts/run_train.sh. The plan is to bring the instance versions into package v3 and
say so plainly to the user. Check the list and say what else must follow.
