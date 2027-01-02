# Red team check 2027-01-02: the MoE launch (test fix, diagnostic, registration, first lines)

Start 16:18:42 +08, end 16:24:10 +08.

## Reads and runs

**Container files read, 16:18–16:24.** I did not touch the instance.
- moe_0102_testfix.diff 857d8af1cd2e388d.
- tests/test_gpu.py 067ee50f08be4834.
- diag_moe_compile_0102.py 702931ae2106f88f.
- entry_0102_1612.md 47961600dd69dd2e.
- instance_copies/launch_records_0102_1613.txt 8a55a17d9396650f. This is a hand copy of the instance's terminal; everything in it about the instance rests on that copy.
- analyze_moe_0102.py 0ce8a90a5e30779d.
- In the repo: layers.py 8261ba6336feea30, model.py f4f9ddb1d95219ed, train_utils.py (Logger.log).
- scripts/run_train.sh in three container copies.

**Runs, on copies in /tmp/rtmoe3 (nothing under /home/claude was changed):**
- moe_0102.diff and then moe_0102_testfix.diff applied to a fresh copy of /home/claude/gdn2_0102/repo with `patch -p0`, with no .orig or .rej files. They give test_gpu.py f0d1ac0ad1955504 and then 067ee50f08be4834, and the whole tree then equals /home/claude/moe_0102/repo.
- pytest --collect-only of test_model.py, for the MoE test count.
- Claude Science cell run_cyfarzpyj4s7p9wfxptyqfzj0p: FLOPs ratios, the time adjustment, the neighbour effect, the smoke-based speed prediction, and the odds for the flip statement.

## Counts

**0 blocking, 0 important, 6 minor.**

- The runs train with exactly the registered code and configs.
- The replay test is sound for what it now claims.
- The registration's diagnostic sentence overstates its evidence, but its conclusion stands on the replay test.
- The rest is record corrections and small additions.

## Minor

**M1. The diagnostic sentence in entry_0102_1612.md:2, (1): I agree it overstates.**

What the record shows (launch_records:19):
- "Every token differing by more than 0.05 is at or after such a flip" says little:
  - 1993 of the 2048 tokens (97.3%) are at or after the first flip of their sequence.
  - 86 tokens placed at random would all land there with probability 0.091.
- "Before the first flip the gap is at most 0.016" rests on the 55 earliest tokens (2.7%), where the mixers carry the least context. The value 0.015625 = 2⁻⁶ is one bf16 step at that logit size.
- The diagnostic did not measure the two things that would have been informative:
  - the gap at the 80 flipped tokens themselves against the unflipped later ones;
  - the margins between the k-th and (k+1)-th router probability at the flips.
  So "bf16 near-ties" is a plausible reading, not a measurement. The tenfold router's 2.2% supports it.

**The conclusion stands on the replay test alone.**
- The failing comparison (0.1826) and the passing one differ only in that the passing one fixes every layer's top-k to the eager pass's choice.
- With the same routing, compiled and eager agree within the test's limits (logits max abs < 5e-2, gradients relative L2 < 5e-2).
- So the excess came from different routing decisions, not from the compiled arithmetic. What the entry lacks is the measured gap under replay: it records only "PASSED".

**Separately:** records/diag_moe_compile_0102.json is not JSON. It holds two log lines ("[model] …", "[gdn] …") before the JSON line (launch_records:16–19), so a reader must take its last line.

**Proposed append-only note for decisions.md, on both sides:**

> - 2027-01-02 HH:MM correction to the 16:12 registration, (1) (red team rt_check_moe_0102_launch): the diagnostic's statements "every token differing by more than 0.05 is at or after such a flip" and "before the first flip the gap is at most 0.016" are weak evidence. 1993 of the 2048 tokens are at or after the first flip of their sequence (a flip changes every later token through the mixers; 86 tokens at random would all lie there with probability 0.09), and the 0.016 (= 2⁻⁶, one bf16 step) rests on the 55 earliest tokens. The conclusion rests on the replay test: with each layer's top-k fixed to the eager pass's choice, the compiled logits and training gradients agree with the eager ones within 5e-2 (max abs and relative L2), so the 0.18 came from different routing decisions between the two passes, not from the compiled arithmetic. That bf16 near-ties cause the flips is a reading, not measured. records/diag_moe_compile_0102.json holds two log lines before its JSON line (take the last line). The MoE CPU tests are 16 (14 test_moe and variants kw14 and kw15), all passed in the 162 (the grep counted 15). Measured speed: moe about 141k tokens/s (0.68x the base's 207,463, with dense3 beside it) against the smoke-based 162.6k, so its expected end is about 18:15, 2 h 02 min after its start, not 1 h 50 min; dense3 about 164k, end about 18:00.

**M2. entry:2 and launch_records:12: "all 15 MoE CPU tests" is one short.**
- The collection has 14 `test_moe_*` items plus the two MoE variants, test_variants_forward_backward[kw14] and [kw15] (16 variants, kw0–kw15).
- The grep `kw1[56]` matched kw15 and a nonexistent kw16, so kw14 was missed.
- The suite's "162 passed, 0 failed" covers all 16, so only the count is wrong. It is covered in the M1 note.

**M3. entry:3, (2): the expected end is out of date.**
- The entry says "expected ends about 1 h 50 min after the launch, inside the 2-hour estimate".
- The first lines (launch_records:36–40) show moe at 146.6k tokens/s alone and 138.8k with dense3 beside it, about 141k on average. That is 0.867 of the smoke-based 162.6k (178,147 × 207,463/227,271).
  - Training then takes 118.2 min, and the end is about 18:15: 2 h 02 min after 16:12:33, 2 min past the 2-hour mark.
  - dense3's prediction held (164k against 161.6k), so the shortfall is moe's eager, host-synced routed path. GPU utilization was 82% against dense3's 100% (launch_records:48–49).
- This is not "clearly past" under the m4 rule.
- Fix: the M1 note's last sentence, and one line to the user at the 17:10 check: "moe ends about 18:15, dense3 about 18:00; report and shutdown after that".
- For later runs: smoke tokens/s do not transfer to an eager routed path.

**M4. tests/test_gpu.py:203 replays `recorded[state["i"] % n_moe]`.**
- The modulo would hide a call-count mismatch: if a pass called `route` more or fewer times than there are MoE layers, it would silently reuse recordings.
- Fix: assert `state["i"] == n_moe` after each replayed pass.
- Separately, no GPU test compares the routed layer with the per-token reference on CUDA; the CPU tests cover the logic. A bf16 CUDA run of `_moe_reference` against one MoE layer would close that gap. It can run after the runs and is optional.

**M5. analyze_moe_0102.py is fine for the real keys, but not yet exercised on them.** See item 4.
- Run `--partial` to /tmp at the 17:10 check, after moe's passes at 1000 and 2000. The routing line must show step 2000 and 8 layers (L00_G … L07_A).
- Also report, as a sensitivity and not a change to the rule, moe's median tokens/s after dense3's DONE. That covers about the last 700 steps, alone, in the cooldown.
- The neighbour effect is about +0.0042 BPB, 0.0775 × ln(146.6/138.8). The whole m1 time adjustment at 141k is +0.0299, against the registered illustration of +0.033 at 0.65×.

**M6. Disk.**
- Free space at launch was 6,709,735,424 B (launch_records:27), 0.23 GB below the entry's 6.94 GB; both are above the 6.50 GB condition.
- The two-checkpoint peaks come at every 1000 steps.
- Record `df` of the data disk at the 17:10 and 18:20 checks.

## The four questions

**1. The replay test (test_gpu.py:169–237).** It tests what the registration says: that the compiled model gives the eager logits and training gradients given the same routing.
- **Nothing is bypassed.** The patch (line 221) replaces only `MoE.route`'s top-k ids (203–206).
  - `_routed`'s sort, split, gather, weighting and aux terms run exactly as in training.
  - The weights are recomputed from the pass's own fp32 probabilities through `probs.gather` (205), which sends the router the same gradient as `topk`'s values do.
  - The shared expert and everything around the graph break are in the comparison.
- **An ordering bug in sort, split or gather would not show here.** It never could in an eager-against-compiled test, because `_routed` is the same eager code in both passes. The CPU per-token reference tests (float64 and bf16) cover that, and they run the same `_routed`. See M4 for a CUDA-side check.
- **A wrong compiled mixer or shared expert is not hidden.** It would still change the logits and gradients under the replayed routing.
- **The bf16 step still checks what m6 asked for.** The eager-against-compiled gradient check (autograd across the graph break) now runs under the same routing, the only form in which it is meaningful. The real compiled step afterwards (232–237, outside the patch, with the layer's own routing) still checks: a positive aux sum, every gradient defined and finite, and the router moving.

**2. The diagnostic.** See M1: I agree it overstates, the conclusion stands on the replay test, and the note text is given there, including the .json format.

**3. The launch.**
- **The worker start lines match the registered files** (launch_records:26–29):
  - abl_moe_0102.sh a0b349895da95ebd, specs_moe_0102.txt f612e9916a0127d9;
  - config.py ab754cef4320bbde, model.py f4f9ddb1d95219ed, layers.py 8261ba6336feea30, flops.py c3f03fa8370c5d3e, gdn.py c798c2410aae427c;
  - run_train.sh db5848c6c49c9d23, which equals the container copies; lm05b_env.sh 6f860fc1272557b5, as on 01-01; fla 0.6.2.
  - The command lines equal the specs lines, and GPU 1 started 73 s after GPU 0.
- **The configs match:**
  - moe: 110.3M parameters, 76.7M non-embedding, Muon 76.5M, AdamW 33.7M, accumulation 2.
  - dense3: 110.2M, 76.7M, 76.5M, 33.7M.
  - FLOPs per token from config.json: 1.000392 and 1.451445 of the base's 501,705,792 (registered ×1.0004 and ×1.4514).
- **The first lines look like the base's.** At step 20, loss is 11.111 against 11.093 and grad norm 1.51 against 1.59. Both logs have no non-finite or skipped steps.
- **Nothing in the rule or the analysis is affected by the lower speed.** The time-adjusted m1 will carry about +0.030 (0.68×), about 0.004 of it from the neighbour (M5). The registered reading already covers that case. Only the expected end changes (M3).

**4. analyze_moe_0102.py against the real keys.**
- `routing()` (115–128) splits "diag/L{i:02d}_{kind}/moe_*" into exactly two parts and keeps the last pass that has moe_train_share_max for all 8 layers. That will be the pass at step 7000, since the diagnostics run at step % 1000 == 0 and there is no final pass at 7630.
- Logger.log writes {"step", "time", **metrics} per call. The diagnostics line also carries the mixer and resid_rms keys, which routing() ignores because they lack "/moe_", and l0gate keys, which are outside "diag/".
- `healthy` is a Python bool, since the values come from json, so the `is not True` test (217) is safe.
- Nothing breaks, but the moe-specific parsing has only run on synthetic records (M5).
