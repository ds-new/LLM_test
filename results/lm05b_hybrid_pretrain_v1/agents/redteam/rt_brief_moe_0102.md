# Red-team brief: 01-02 tiny mixture-of-experts comparison (before any GPU time for it)

User (12:10): "moe的对比也做" — run the tiny MoE comparison proposed at 10:40 (a same-active-compute MoE, a
same-total-parameter dense model, and the base). The four 01-02 linear-attention ablations (gdn2, gdn_wide, base, kda)
are training now on the instance with the Gated DeltaNet-2 code; their registration is in
/home/claude/gdn2_0102/dec/entry_0102_1225.md. The MoE code is installed only after those four finish (about 15:45),
then the MoE runs go on both GPUs (about 2 hours), then the report and the instance shutdown (user's go-ahead).

Files to review (container only; read, do not write anywhere except your report):
- Code: /home/claude/moe_0102/repo (the Gated DeltaNet-2 repo plus the MoE option); the change as a diff:
  /home/claude/moe_0102/abl/moe_0102.diff (against /home/claude/gdn2_0102/repo, which equals the instance's repo now).
  Files: lm05b/config.py, lm05b/model/layers.py (MoE, _Expert, the aux holder), lm05b/model/model.py (Block, init,
  hidden/forward/_with_moe_aux, diagnostics, param_specs), lm05b/tools/flops.py, tests/test_model.py (MoE tests at the
  end, two variants in test_variants_forward_backward), tests/test_gpu.py (test_moe_compiled_matches_eager_and_bf16_step).
  lm05b/train.py and lm05b/optim/build.py are unchanged (read them for how ce_sum, mult and the AdamW groups are used).
- Run files: /home/claude/moe_0102/abl/{abl_moe_0102.sh, specs_moe_0102.txt, check_moe_0102.py (PINNED placeholders are
  filled in after your review), smoke_moe_0102.py, analyze_moe_0102.py, verify_off_moe_0102.py, runbook_moe_0102.md,
  dec_0102_moe_register_draft.md}. The wrappers and scripts derive from the reviewed 01-02 files in
  /home/claude/gdn2_0102/abl_0102/ (abl_0102.sh, check_abl_0102.py, smoke_0102.py, analyze_abl_0102.py).
- Results so far: container CPU pytest of the MoE repo 148 passed, 14 skipped (GPU tests); verify_off_moe_0102.py in the
  container: default, kda and gdn2 bit-identical (state, logits, training loss sums, gradients); check_moe (local copy
  with container paths): 0 problems; analyze_moe_0102.py tested on synthetic runs in /tmp/ana_moe.

Questions (beyond any you find yourself):
1. Correctness: routed forward and backward (sort, split, gather, weights), the per-token reference test, the
   zero-gradient behaviour for unused experts, dtype handling under bf16 autocast (router fp32 softmax, weights cast).
2. The aux terms: added to ce_sum as (aux_sum - aux_sum.detach()) with aux_sum = sum of per-layer per-token terms x the
   micro batch's tokens; is the gradient scale right given train.py's mult = world / n_valid and gradient accumulation?
   Is it right that the logged train/loss excludes them? Global holder _MoEAux: reset in hidden(), taken in forward();
   any path (activation checkpointing, token_nll, eval, diagnostics, per-source loss, two forwards before one backward)
   where terms leak, double-count or go missing?
3. torch.compile: MoE._routed is a @torch.compiler.disable method that mutates buffers (load_acc, aux_acc) and appends
   to the holder; the shared expert stays in the compiled graph. Recompilation or guard problems? DDP (world > 1) is not
   used here; note anything a future multi-GPU run would need.
4. Optimizer: router on AdamW (moe_router, wd from adam_wd), experts on the MLP's Muon groups per expert matrix. Muon
   gives each expert a full-size update although it sees about a quarter of the tokens: a problem for this comparison?
5. Init: every expert initialised like the dense MLP (normal 0.02, downs at the scaled out std); router normal 0.02.
6. The design: moe (8 experts x 512, top 2, shared 512; active width 1536 = base d_ff) vs dense3 (d_ff 4608, same total
   parameters, 1.45x FLOPs) vs t0102_base. Are m1/m2/m3, the time- and compute-adjusted differences, the share m1/m2,
   the routing-health thresholds (max <= 2/E, min >= 1/(2E)) and the two readings of the rule sound, and does the draft
   registration claim more than one seed at the tiny shape can support? Anything missing that should be registered now
   (e.g. what to conclude if m1 is lower but the time-adjusted difference is positive)?
7. Operations: install only after the four runs end (no run imports changed code); disk (8.7 GB free before the four,
   gdn2 and kda keep one checkpoint each); the wrappers' refusals; the runbook order; time to shutdown.

Report: /home/claude/moe_0102/abl/rt_check_moe_0102.md — findings as blocking / important / minor, each with the file
and line, the failure scenario and a concrete fix; record your read times. Container files only.
