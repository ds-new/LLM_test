# Red team check 2027-01-01 20:24: report sections 14–15, figure 9, READMEs, package tree

Standing red team, task rt0101, prefix `rt0101_`. Start 20:24:11 +08, end 20:30:32 +08.

How this was done:
- Container files in /home/claude/upload_pkg_v3/ were read only.
- The instance was read by GET through `getn` (cache no-store): 2 reads at 20:29:08, of records/gen_0101.json and records/gen_0101_r2.json. No writes, no terminal, no sh2/sh3/put/getf, and no globals but `rt0101_*`.
- The arithmetic ran in Claude Science cells, on the package files: run_37t6k0bv764vm07h9mdng4g7bg, run_2gvm0yfm4xwy4sjeg0ph75xfn8 and run_g5wdk1e4z6at494yfskc9arrfg.
- The three citations were checked against their arXiv abstract pages.

## Counts

**0 blocking, 2 important, 11 minor.** The numbers hold. Two wording fixes matter before anyone reads the section.

## Important

**I1. Section 14's per-step gaps have no unit.**
- The paragraph "差距随训练拉大（图 9c）" reads: "L2 比 L3 的差在第 1000–3000 步是 +2.4 到 +4.5，第 4500 步起是 +4.1 到 +9.6，最后 +9.6（…那一点是 −10.6）".
- These are 10⁻³ BPB. The next sentence gives "0.012–0.018" in BPB, so a reader can take +9.6 as BPB.
- The values themselves are right: the L2 − L3 series, in 10⁻³, is −1.0 at 500; then 2.4, 3.8, 2.6, 4.5 and 3.2 for 1000–3000; −10.6 at 3500; 4.7 at 4000; then 7.5, 8.4, 4.1, 6.3, 8.1, 9.5, 9.5 and 9.6 for 4500–7630.
- Fix: add "（单位 10⁻³ BPB）", or write them as 0.0024 … 0.0096.

**I2. Figure 9d's title repeats the gate claim that the text already corrected.**
- The title "L2 的门几乎线性长到 0.53" is not true of the last stretch. The gate is linear only to step 6000 (0.497), then flat in the cooldown: 0.530 at 7000 and 0.532 at 7630 (results JSON).
- Section 14's text already says this correctly ("冷却期间趋平").
- Fix: title it "L2 的门在冷却前几乎线性增长，冷却中趋平在 0.53；L1 的门均值停在约 0.3，通道间分化大".
- Also label the two bands by run: at present the only note is "色带：各通道的最小到最大", and where L2's blue band lies over L1's orange one it looks grey.

## Minor

**m1. "各自种子差的 4–9 倍".** The four non-math L2 − L3 differences are 3.8 (wiki) to 9.6 (en_web) times their domain's seed gap. Write "4–10 倍", or "3.8–9.6 倍".

**m2. The φ range for the middle loop.**
- I recomputed with the stated model, L = E + A·N_eff^(−α) and N_eff = N_once + 2^φ·N_rec:
  - E and A are fitted through the reference and L3, or through L0 and the reference;
  - 4,866,284 parameters per block, with or without the 33,554,432-parameter embedding;
  - α = 0.2, 0.3 and 0.4.
- Middle loop: φ = 0.623–0.632 without the embedding and 0.649–0.655 with it, so 0.62–0.66. The text says 0.61–0.65.
- Full loop: 0.41–0.43 and 0.48, so 0.41–0.48, which matches.
- Fix: restate the middle range, or give the exact method used.

**m3. The paraphrase of Schwethelm et al.** "每多循环一遍大约只抵半个独立的块（φ = 0.46）" misreads φ, which is an exponent.
- The abstract of arXiv 2604.21106 ("How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models"; Schwethelm, Rueckert, Kaissis; v1 22 April 2026) fits a "recurrence-equivalence exponent" φ = 0.46 in an iso-depth sweep of 1, 2, 4 and 8 recurrences.
- So r passes count as r^φ copies: two passes are about 1.38 copies, and the second pass is worth about 0.38 of a unique block, not half.
- Suggested text: "r 遍相当于 r^0.46 份独立参数（两遍约 1.38 份）".
- The abstract's "a 410M looped model matches a 580M non-looped model but costs as much to train as a 1B one" supports "同算力下循环更差".
- The other two citations resolve and match their abstracts:
  - arXiv 2502.17416: "Reasoning with Latent Thoughts: On the Power of Looped Transformers", Saunshi, Dikkala, Li, Kumar, Reddi, ICLR 2025. Depth over parameters; a reasoning/memorization dichotomy.
  - arXiv 2611.19446: "Architectures and KV Replay for Depth-Recurrent Language Models", Licakova, Schmidinger, Hauzenberger, Böck, Hochreiter, 17 November 2026. The KV cache grows with recurrence depth; recurrent KV replay addresses it.
- "未读全文" is right for all three.

**m4. "有独立的前后段时（中间循环），第二遍更值".**
- 0.61 against 0.44 compares two different setups and baselines (8 blocks with L3 against 4 blocks with L0), one seed each. A rough per-run seed SD of 0.0008 gives about ±0.05 and ±0.03 on the two shares.
- Add "单种子、两个不同的基线" to the sentence. "原因没有检验" can stay.

**m5. "重要项全部采纳".** The 17:05 entry (5) records G-I3 as changed: the reading stands as a default, and the report offers a rerun instead of asking the user. Write "重要项全部采纳（G-I3 改为写明读法、提供重跑）".

**m6. lm05b_hybrid_pretrain/README.md line 17 says "CPU 126 项".**
- The recorded instance run (records/pytest_cpu_0101.log) has 124 passed and 12 skipped, the GPU tests.
- The 17:05 entry (4) says tests/test_loop.py (aded280eae166e21) was included in that run.
- Fix: write 124, or name the run that had 126. README_en.md gives no number.

**m7. The 光合作用是 reading.** "定义对" is generous: the first clause "光合作用是植物进行光合作用的基本过程" is circular, and the second sentence gives the right definition. Write "第一句是循环定义，第二句的定义对；…".

**m8. fig9_draw.py (3b5fa5fc68522ffd) cannot run from the package.**
- It chdirs to the analysis sandbox's folder (/root/claude-science-work/claude-<id>/results) and reads /home/claude/loop0101/records_0101/records/abl_0101_results.json.
- Point RES and CUR31 at the package's agents/abl_0101/records/abl_0101_results.json and agents/abl_1231/records/abl_1231_curves_compact.json.
- Also say that it loads the figure-style kernel of the analysis plugin.
- The sandbox id in the path is harmless, as for rt_check_2155 and rt_check_0200.

**m9. Figure 9c.** The title speaks of L2 − L3, but the panel plots each run minus the reference. Add "（两条蓝线之差）", or plot L2 − L3 directly.

**m10. Caption.** "tiny，72.5M 参数级" fits the reference and L2 only: the runs span 53.0M (L1, L0) to 92.0M (L3) parameters. Write "5,300 万–9,200 万参数".

**m11. READMEs.** The results README's agents/redteam/ row lists the brief and four 01-01 checks. Add this file, rt_check_0101_report.md.

## What was verified (no finding)

**Section 14 tables.** Every value equals the final abl_0101_results.json and g1_0101.md:
- the run means and per-domain values;
- comparisons a–d, L3 − reference and L0 − reference, with their classes;
- a/threshold = 2.89 and a/gap = 8.7;
- L2 − a8 = −0.0140 and L1 − a8 = +0.0235;
- the shares 0.609 and 0.594 (middle loop) and 0.444 and 0.434 (full loop), and per domain math 0.91/0.61, en 0.44/0.35, code 0.47/0.35;
- throughput L2/L3 = 1.025 and L1/reference = 1.037;
- L1 − L0 of 0.0122–0.0181 from step 1000 on.
- The step-3500 outlier is L3's math, 1.2515 → 1.2942 → 1.2167. The L1 gate figures are right: mean 0.185 → 0.302 at 6000 → 0.291, std 0.085 → 0.409, min −0.733, max 1.576.
- The design table's parameter counts and FLOPs match check_abl_0101.json.
- The end times (L2 18:39:01, L3 18:42:34, L0 19:37:51, L1 20:01:31) match the worker logs, and the CPU tests match (124 passed, 12 skipped).

**Single-seed claims.** Conclusion 27 and section 14 carry "每组一颗种子". The math result is labelled "只算提示", and "循环对数学有帮助" is explicitly not claimed. Beyond m4, nothing goes past what one seed supports.

**Section 15.** All 16 readings in the table match gen_0101_r2.md, apart from m7:
- ours right on Paris and the Moon landing; Pythia only on the Moon landing;
- 6 arithmetic and word problems wrong for both;
- r2's "yes" is a false positive, and is stated as one;
- the registered rule counts 3.
- Greedy with and without cache give 100/100 shared tokens on all 16, and the card on the CPU gives 64/64.
- The two runs give identical token ids for all 48 generations (16 greedy, 16 with cache, 16 sampled; GET 20:29:08). Run 1's only failure was loading Pythia: no weights in pythia-410m/main.
- The repetition median is 0.412, with 6 of 16 above 0.5: the maximum is 长城是 at 0.948 and the minimum Einstein at 0.021.

**records_0101 paragraph.** The sizes and sha256 match packer/SHA256SUMS and the packer log: 28,551,846 B 88a8c45f629a4283…, 146,340,841 B 81c2ff84dde91177…, 2,302 record files, 116 sample files and 1 left out by the scan. The wandb pack is 1,762,334 B with the four offline runs (records/pack_wandb_0101.log).

**Package tree.** All 10 scripts match the listed hashes:
- abl_0101.sh 6762926e8c2b9dfc, specs 65479810966c530b, check f18bf4ee85fa4108, watch 02c2d1b0a30c1064;
- analyze 2108cbb65f690918, gen 58c2c4226b88b1a0, pack_records c26544e5337d3766, pack_wandb 9a541f1698827fd7;
- verify_off_0101b de5cc4c46c0e40d5;
- and fig9_draw.py 3b5fa5fc68522ffd.

**scan_pkg.sh.**
- abl_0101: only pack_records_0101.sh and superseded/pack_records_0101_v1.sh hit, on the `_xsrf` in their own scan regex. Each has 0 of the fixed instance identifiers. There are no IP:port, tokens, hf_ names or UUIDs.
- redteam: clean.
- The only URLs in abl_0101 are pytest's docs link and a model-generated leetcode link inside a sample in gen_0101_r2.md.

## Reads (instance, GET through getn, cache no-store)

| Time | Path (under /root) | Result |
|---|---|---|
| 20:29:08 | autodl-tmp/lm05b_agents/abl_0101/records/gen_0101.json | 200, 76,822 chars |
| 20:29:08 | autodl-tmp/lm05b_agents/abl_0101/records/gen_0101_r2.json | 200, 99,185 chars |

That is 2 GETs, and 71 today. None wrote anything.
