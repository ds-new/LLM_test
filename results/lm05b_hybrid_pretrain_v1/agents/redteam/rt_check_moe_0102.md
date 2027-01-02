# Red team check 2027-01-02: the tiny mixture-of-experts comparison (before any GPU time for it)

Start 12:37:17 +08, end 12:48:56 +08.

## Reads and runs

**Container files read, 12:37–12:52.** I did not touch the instance.
- The brief (e5af5fe2a28b7af2).
- moe_0102.diff d6a438f22f2c3d1e.
- abl_moe_0102.sh a0b349895da95ebd.
- specs_moe_0102.txt f612e9916a0127d9.
- check_moe_0102.py 7ec9e8e9bba63c44.
- smoke_moe_0102.py b3351410358806ef.
- analyze_moe_0102.py bd9eb7d10107c4e4.
- verify_off_moe_0102.py 018e46d9c25b5f11.
- runbook_moe_0102.md 88e79a91d3bcd820.
- dec_0102_moe_register_draft.md e4c4787b27ea6d2a.
- In the MoE repo: train.py, optim/build.py, model.py, layers.py and tiny.yaml.
- For comparison, the 01-02 wrappers and gdn2_0102/dec/entry_0102_1225.md.

**Runs, all on copies under /tmp/rtmoe. Nothing under /home/claude was changed.**
- **The patch.** The diff applies cleanly with `patch -p0` (dry run, then for real, with no .orig or .rej files) to a copy of /home/claude/gdn2_0102/repo. The patched tree equals /home/claude/moe_0102/repo file for file. The six base hashes match runbook step 2.
  - New hashes, for the PINNED and draft placeholders:

    | File | New hash |
    |---|---|
    | config.py | ab754cef4320bbde |
    | layers.py | 616841949aec85d0 |
    | model.py | f4f9ddb1d95219ed |
    | flops.py | c3f03fa8370c5d3e |
    | test_model.py | f0de947a281ddfc3 |
    | test_gpu.py | 24ad3a4aceed3683 |
- **pytest on the MoE copy:** 148 passed, **15** skipped, 163 collected; every skip is a CUDA one. The morning's repo collects 147.
- **check_moe_0102.py**, with the four new hashes filled in, REPO and RUNS pointed at /tmp: 0 problems.
  - moe: 110,266,720 parameters (76,712,288 non-embedding), FLOPs ×1.00039.
  - dense3: 110,233,952 parameters, FLOPs ×1.45144.
  - Parameter gap 0.030%.
- **verify_off_moe_0102.py**, GDN-2 tree against the MoE tree: "identical" for default, kda and gdn2, in state, logits, training loss sums and gradients.
- **A scratch end-to-end test through train.py on CPU** (tests/test_rt_moe_e2e.py, in my copy only):
  - MoE with 4 experts, gradient accumulation 2, per-source loss every 5 steps, diagnostics every 10;
  - 10 steps, then a resume from the step-10 checkpoint to step 20.
  - It passed: losses are finite, per-source keys are logged, and the routing diagnostics appear at steps 10 and 20 with balance loss about 1.00–1.01.
- **Claude Science cells run_2rss9w1xj8adgka21feeax5qxh and run_0c34t0qenjda2wjvyvarnm1zde** (the second checks the small derived numbers quoted here):
  - MLP-branch output RMS at init;
  - checkpoint size estimates;
  - size of the compute adjustment.

## Counts

**0 blocking, 1 important, 11 minor.**

The routed forward and backward, the aux-term scaling, the holder's life cycle and the optimizer groups are correct on every path that these runs use. The important item concerns what the registration concludes, and it has to be settled before step 9.

## Important

**I1. The rule in dec_0102_moe_register_draft.md:5, (4), has no reading for the likely outcome, and its "total budget" verdict rests almost entirely on an extrapolation.**

**(a) Time.** The routed part runs eagerly, with one host sync per layer (layers.py:469), so moe's tokens/s will probably be well below base's.
- At the seeds' slope of 0.0775 BPB per nat, a moe running at 0.65× base's speed pays +0.033 BPB in the time-adjusted difference.
- The likely result is therefore "m1 lower, time-adjusted difference positive". The rule says nothing about that case: it would still declare an active-budget candidate.
- Register: m1 lower with a positive time-adjusted difference means "better per FLOP at this scale, not per second with this implementation". A main-line candidate then also needs the grouped-GEMM throughput measurement at the main shape to bring the time-adjusted difference below 0.

**(b) The total-budget reading.**
- The compute adjustment of m3 is slope × ln(1.0004/1.4514) = −0.0288 with the 3000–6000 slope and −0.0260 with the 4500–6000 slope. That is 8.7× and 7.9× the 0.0033 threshold, so the verdict is mostly the extrapolation.
- That extrapolation is consistent with an additive scaling law, in which the token slope does not depend on model size, but it is still not a run.
- The two slopes differ by 0.0028, nearly the threshold, yet the code uses only the main slope (analyze_moe_0102.py:205).
- Fix:
  - Require m3's compute-adjusted difference to be below −threshold with **both** slopes; otherwise the reading is "inconclusive".
  - Word the result as "the equal-compute estimate favours moe (or dense3)", not "moe is better" (draft (4); analyze:30–31).
  - Record the size of the adjustment beside the verdict.

## Minor

- **m1. runbook_moe_0102.md:19, step 5: the counts are wrong, and "nothing skipped" may be too strict.**
  - The morning's repo collects **147** tests, not 145; with MoE it collects 163.
  - My container run gives 148 passed and **15** skipped, where the brief says 14. Use this figure for the draft's CPU_TESTS.
  - Write the pass condition as: "163 collected, no failure, the skip list equal to the morning's instance run (records/pytest_0102.log), test_moe_compiled_matches_eager_and_bf16_step and the three kernel tests PASSED".
- **m2. runbook:13, step 3.** `patch` is assumed to exist on the instance (this container lacks rsync, for example). Add `command -v patch` first. The fallback is uploading the six files by the halves rule, with the hashes above.
- **m3. Disk: the runbook has no check of its own.** The wrapper checks only ≥ 4 GiB free before each run.
  - Estimated from the parameter groups (fp32 weights, two AdamW moments, Muon momentum), a moe or dense3 checkpoint is about 1.0 GB, against about 0.7 GB for base.
  - With keep_last_ckpts 1, about 2 GB per run exist while a checkpoint is being written, so both runs together can briefly need about 4 GB. The gdn2 and kda checkpoints, kept for the state-norm probe, stay on disk (about 0.8 GB each).
  - Fix: in step 1, record `df` and `du -sh` of runs/t0102_gdn2/ckpt and runs/t0102_kda/ckpt. Pass condition: free ≥ 4 × 1.4 × the gdn2 checkpoint's size + 2 GB (1.4 = moe's parameters over gdn2's).
- **m4. runbook:25–26, step 7: no decision on time.** The user asked at 11:57 and 12:10 for a shutdown after the runs and the report. Compute both runs' expected ends from the smoke test's tokens/s (1e9 tokens ÷ tokens/s, plus evaluations). If moe's end is clearly past the 2-hour estimate, tell the user the new end and shutdown time before launch.
  - Also give "near 0.115" a range, such as 0.10–0.14 (the z term depends on the router's logit scale).
- **m5. Router precision (layers.py:454).**
  - Under bf16 autocast the router matmul runs in bf16, and only its output is cast to fp32. Top-k therefore sees bf16-rounded logits: near-ties break toward the lower expert index, and the z-loss sees rounded values.
  - ST-MoE's selective precision computes the router in fp32. Fix: `with torch.autocast(xf.device.type, enabled=False): logits = F.linear(xf.float(), self.router.weight.float())`. It is cheap: 512 × 8 per layer.
  - This changes MoE numerics only, so the default path and verify_off are unaffected.
- **m6.** test_gpu.py:169 compares compiled and eager only for inference logits, and checks only finiteness for training. One training step compared eager against compiled, gradients within a bf16 tolerance, would cover autograd across the graph break around `_routed`.
  - A CPU bf16-autocast check against `_moe_reference` would cover the weight cast at layers.py:473. The float64 test cannot see it.
- **m7. Wording.** "No atomic scatter" (layers.py:422; draft (1)) holds for the forward only. The backward of both index_selects is an index_add, which uses atomics on CUDA. Say "no atomic scatter in the forward".
- **m8. Note in the registration that the comparison is of the mechanism as implemented, including its init and optimizer.**
  - **Init** (Q5): at init, the MLP branch's output RMS is 0.71× base's for moe (two 512-wide experts averaged with weights of about ½, plus the shared 512) and 1.73× for dense3. This is inherent to the widths, as with gdn_wide in the morning.
  - **Optimizer** (Q4): Muon gives each expert matrix a full-size orthogonalized update from about a quarter of the tokens, and the expert matrices' shapes differ from the dense MLP's, so Muon's scaling differs. That is how Muon is applied to routed experts, and it is no reason to change anything; say so beside (a).
- **m9. Interpretation caveats to register.**
  - The G1 threshold comes from dense seeds, and an MoE's seed-to-seed spread is usually larger because of routing. "Lower" for moe is therefore less certain than for a dense variant; the rule already asks for a second seed.
  - At 1B tokens, moe sees about 13 tokens per non-embedding parameter. MoE gains usually grow with tokens, so the tiny result says little about a 2B-total line ("e.g. about 0.5B active, 2B total" in (4)).
- **m10. Throughput comparability.** t0102_base ran on GPU 0 next to kda; moe will run on GPU 0 next to dense3, which has 1.45× the FLOPs and more data-loader load. Note that the time-adjusted m1 compares throughputs measured next to different neighbours. The 12-31 pairs give a 0.0–0.8% GPU-to-GPU spread, but not this.
- **m11. Future-only notes (not used here; activation_checkpointing is off, world = 1).**
  - With activation checkpointing (model.py:213), the recompute in the backward runs `_routed` again with grad on. It then adds a second set of counts to load_acc and aux_acc (the shares stay right, the counts double), and leaves a stray term with a graph in the holder until the next reset. It has no gradient effect.
  - Under DDP, `broadcast_buffers=True` overwrites load_acc and aux_acc on ranks other than 0 at every forward. This is harmless for rank-0 logging, but it is a per-step broadcast; use broadcast_buffers=False or plain tensors.
  - f_i is per rank, and there is still one host sync per layer.
  - The class-level holder assumes one model per forward at a time. A teacher, EMA model or threaded evaluation would mix terms.

## Questions in the brief, answered

1. **Routed forward and backward.**
   - The sort, split, gather and weights are right. The inverse permutation restores the token-major slots; slot j belongs to token j // k.
   - The per-token float64 reference test covers four variants (with and without a shared expert, top-1, top-4), including gradients of x, the router and every expert.
   - Unused experts get zero, not None, gradients (the test, and the empty-slice path in the e2e run).
   - The dtypes are right: fp32 softmax and top-k, weights cast to the experts' bf16 output. See m5 and m6.
2. **The aux terms.**
   - The scale is right. train.py's loss is (ce_sum + aux − aux.detach()) × world/n_valid, summed over the accumulation steps. So the objective is mean CE + Σ_layers(0.01·balance + 0.001·z), with each micro batch's term weighted by its share of the valid tokens. This is the Switch and ST-MoE form, and its value equals the CE (test_moe_aux_enters_the_gradient_not_the_value).
   - The logged train/loss excludes the terms, which is right for comparison with the dense runs. Their value reaches the logs only through the diagnostics pass (moe_train_balance_loss and moe_train_router_z).
   - The holder, path by path:
     - token_nll: no_grad, no terms, reset first.
     - Evaluation: model.eval().
     - Diagnostics: eval and no_grad. layer0_gate_stats' second pass only finds the accumulators already reset, and its "_share_h" filter does not catch the moe_* keys.
     - Per-source loss: runs before the step's forward, which resets first.
     - Two forwards before one backward: each forward takes its own terms.
   - None of these leaks or double-counts. Activation checkpointing would (m11), but it is off.
3. **torch.compile.**
   - `_routed` runs eagerly behind a graph break. The buffer mutations and the list append happen there, so they set no guards.
   - The shared expert stays in the compiled graph.
   - Recompiles happen only for train/eval and grad/no-grad, as for the dense runs.
   - For multiple GPUs, see m11.
4. **Optimizer.**
   - The router is in AdamW group moe_router: lr 2e-3 (multiplier 1), weight decay adam_wd = 0 (tiny.yaml sets no adam_wd).
   - The experts are in the MLP's Muon groups, with the gate/up row split as the dense MLP.
   - This does not bias the comparison toward either side (m8).
5. **Init.** It is as described, and the downs of the routed and shared experts use the scaled out std (model.py:172). For the scale consequence, see m8.
6. **The design.**
   - m1, m2 and m3 are sound, and the FLOPs and parameters are as stated (check output).
   - The share m1/m2 is a useful effect size.
   - The health thresholds are reasonable. The last pass, at step 7000, covers steps 6001–7000.
   - The draft's "candidate, needs a second seed" fits one seed. "Moe is better" does not (I1b).
   - What is missing: the I1a reading, and I1b's two-slope condition.
7. **Operations.**
   - Installing after the four runs end is right, and the runbook keeps the repo untouched until then.
   - The wrapper's refusals are the 01-02 v3 ones plus the moe_experts check.
   - See m1–m4 for pytest counts, patch, disk and time.
   - The runbook order is right: done check, backup, patch, upload, pytest, verify_off, smoke, check and dry runs, registration, workers, analysis, pack and shutdown. It still needs m2's patch check and m3's disk check in steps 1–3, m4's ETA message after step 7, and I1 in the draft before step 9.
