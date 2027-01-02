**0 blocking, 1 important, 11 minor.**

# Red team check 2027-01-02: report section 16, conclusions 29–31, figures 10–11, READMEs, the update package and the push plan

Standing red team, task rt_check_0102_report. Read 18:50–19:13 +08.

How this was done:
- Container files only, with no instance access. I edited no file except this one.
- Every number was checked against agents/abl_0102/records/ and the 01-02 entries of decisions.md (lines 384–406, da2fc01a31d59387). I checked REPORT.md 6e20b8fc51af13c1 and the trial package /tmp/dry_0102.tar.gz (ca06c1c482ae90c4, 124 files, extracted to /tmp/dry_0102_x).
- The numbers were computed in Claude Science cells:
  - run_1gg1j436m0pqnnw150xvcvn0ge and run_8qtypshkq8dngbr61w2ht0pe71: the 16.1 and 16.2 tables;
  - run_r88whfeveyt139bza88b74ary8: proxy size;
  - run_bqky7f25f9xs47vsaqez814tad: run durations;
  - run_k6d7g1105wjf02p3c2hm00wbw0: smoke ratios and tokens per parameter;
  - run_186j8rnj3sfz0tamay7jp2geyx and run_xeck8ztyvkp4cvvfjcyshvc6nn: all comparisons at full precision;
  - run_vq5tj8jcc9287hv8q6hxx7ebs0: the GDN-2 gate source.
- My scratch folder is /tmp/rtpush0102/. It holds my own copies of the push rehearsal; the coordinator's /tmp/rh0102 is untouched.

## Blocking

None. Nothing that is running or queued has to stop, and no script is wrong as written. The push plan works on the trial package (see "What was verified", item 6).

## Important

**I1. REPORT.md:38 (conclusion 29) and REPORT.md:674 call the result "consistent with the independent comparison (Cerruti et al. 2026)". Only the verdict is consistent. The registered prior is contradicted, and the speed order is reversed.**
- The prior, as the report states it at REPORT.md:613 and as it was registered at decisions.md:388:
  - at equal tokens, GDN-2 is 0.018–0.024 worse than GDN, and KDA is best;
  - GDN-2 runs at 80.7–83.3% of the fastest setting and KDA at 68.5–74.4%, so GDN-2 is faster than KDA.
- Here (abl_0102_results.json):
  - s1, gdn2 − reference, is −0.006651, classed "lower". So GDN-2 beats the scalar-decay GDN by twice the threshold, the opposite sign to the prior.
  - b, gdn2 − kda, is −0.000147. GDN-2 ties KDA; it is not worse.
  - gdn2 runs at 0.858 of kda's tokens/s, so here GDN-2 is slower than KDA.
- Two things do agree: the two gates add nothing measurable on top of KDA or a parameter-matched FFN, and KDA is not worse than GDN. A reader of the conclusions list will take "一致" to cover the loss gap and the speed as well.
- Fix, conclusion 29 (line 38). Replace "这与独立比较（Cerruti 等 2026）一致。" with "不采纳 GDN-2 这一点与独立比较（Cerruti 等 2026）相同，但细节不同：他们在同 token 下 GDN-2 比 GDN 差 0.018–0.024、吞吐高于 KDA；这里 GDN-2 比标量衰减的参照好 0.0067、与 KDA 持平，吞吐只有 KDA 的 0.86 倍。"
- Fix, line 674. Replace "同参数、同算力下它和宽 FFN 分不开，和 KDA 也分不开，吞吐又只有基线的 71%。这与独立比较（Cerruti 等）一致，" with "它和同参数、同算力的宽 FFN 分不开，在 KDA 上加两个门也没有可测的收益（b = −0.0001），吞吐又只有基线的 71%。不采纳这一点与独立比较（Cerruti 等）相同，但他们的 GDN-2 比 GDN 差、比 KDA 快，这里 GDN-2 比参照好 0.0067（与 KDA 的 −0.0065 分不开）、吞吐只有 KDA 的 0.86 倍；". Keep the rest of the sentence ("与 GDN-2 原文不一致；…").

## Minor

**m1. REPORT.md:3 and update_reports_index.py:12 both carry the export time "19:40". It is 19:13 now.**
- build_pdf_0102.py takes the export time as its third argument (line 18), and that argument goes into the PDF byline (line 58).
- Fix: export with exactly the time written in those two places. If the export happens at another minute, change both text stamps first, then build and package.

**m2. REPORT.md:738 says "今天的 7 组 tiny 运行".** There were 6 runs: gdn2, gdn_wide, kda, base, moe and dense3. Line 5 says 6. Fix: "今天的 6 组 tiny 运行".

**m3. REPORT.md:5 says "三个线性注意力变体的 tiny 消融".** gdn_wide does not change the linear attention; it is the wide-FFN control.
- Fix: "GDN-2、KDA 和同参数宽 FFN 对照的 tiny 消融".

**m4. REPORT.md:739 says "同参数同算力下与宽 FFN、与 KDA 都分不开".** Only gdn_wide matches gdn2's parameters and FLOPs. kda has 73.6 M parameters and 1.014× the compute, against gdn2's 79.9 M and 1.089×.
- Fix: "与同参数同算力的宽 FFN 分不开，在 KDA 上加门也没有可测的收益". Line 674 is covered by I1.

**m5. REPORT.md:644: the 16.1 table gives the reference 204,664 tokens/s with no note.**
- The time adjustments for c, d and s1 use base's 207,463, as the JSON's tps ratios show (kda/ref 0.8317 is kda against 207,463).
- A reader who recomputes c from the table gets +0.0067, not +0.0078.
- 16.2 already has the note (line 707). Fix: "204,664（折算时用同日 base 的 207,463）".

**m6. REPORT.md:664 says "第 7000 步检查点".** The gate means are from the step-7000 diagnostics pass (gdn2_gates.step = 7000). The kept checkpoint is the final one at step 7630. Fix: "第 7000 步的诊断".

**m7. REPORT.md:698: section 16.2 names only the launch and end-of-run reviews.** 16.1 names its two design reviews (line 634). The MoE design reviews are cited nowhere in the report; only the results README lists them. They are:
- rt_check_moe_0102, 0 blocking, 1 important, 11 minor, all adopted (decisions.md:396);
- its recheck, 0 blocking, 0 important, 3 minor.

Fix: insert before "红队审了改过的 GPU 测试": "红队在开跑前审了 MoE 的设计两轮：rt_check_moe_0102（0 阻断、1 重要、11 次要，全部采纳）和复查（0 阻断、0 重要、3 次要）；".

**m8. Figure 11 (280ab225ece38b6f) and its caption at REPORT.md:729.**
- **Panel a.** The compute-adjusted triangles for m1 and for moe − reference sit exactly under the filled dots. The compute ratio is 1.0004, so the adjustment is about 0.00003. In fig11_draw.py the triangle is drawn at line 71 with zorder 3, under the dot at line 72. The caption promises triangles, and two are invisible.
  - Fix: after "空心三角是按算力折算的差（斜率都是 0.0775）" add "；m1 和 moe − 参照的算力比是 1.0004，三角与实心点重合".
- **Panel d.** The legend entry "登记的健康范围" is invisible. Its swatch (fig11_draw.py:143, #F2F2F2) is drawn on the band itself (line 135, same colour), with the legend at upper right (line 153). The caption does explain the band, so this is cosmetic.
  - Fix: give the swatch an edge, e.g. `a4.fill_between([], [], [], facecolor='#F2F2F2', edgecolor='#A0A0A0', lw=0.6, label='登记的健康范围')`, then redraw.

**m9. The test counts do not add up: 162 on the instance, against 149 + 15 = 164 in the container.** The statements are in lm05b_hybrid_pretrain/README.md:81 and README_en.md:152–153.
- The reason is recorded: the instance's tests/test_fetch.py (283d845101279cba) has two tests fewer than the package copy (decisions.md:385; runbook_moe_0102.md:24–25). No README gives it.
- Fix, README.md: after "162 项通过、0 项跳过" add "（实例上的 tests/test_fetch.py 比这份少两项，lm05b/data/fetch.py 相同）".
- Fix, README_en.md: after "162 tests with none skipped" add "(the instance's tests/test_fetch.py has two tests fewer than this tree's; lm05b/data/fetch.py is identical)".

**m10. smoke_0102.py (0bf26072543f57ef) and verify_off_0102.py (bc39930d64e1a7a3): the package says nothing about their instance-side hashes, and one sentence implies more than is recorded.**
- 22 packaged 01-02 scripts and diffs were used on the instance. These two are the only ones whose hashes appear in no record, nowhere in decisions.md and nowhere in endrun_0102.md.
- The other 20 do appear:
  - abl_0102.sh and specs_0102.txt, and their MoE counterparts, in the worker start lines;
  - the end-of-run scripts in endrun_0102.md;
  - the rest in decisions.md.
- fig10_draw.py, fig11_draw.py and scan_archive_test.sh ran only in the container, so they need no instance hash.
- runbook_0102.md:30–31, step 6, says "hashes as in the container" with no bracketed result. decisions.md:390 then says "Runbook steps 1 to 10 passed".
- What is on record is consistent with the packaged scripts. The records smoke_0102.json and verify_off_0102.txt have exactly the output formats these two scripts print (smoke_0102.py:59–79, verify_off_0102.py:57–58). No result depends on more than those outputs.
- Fix: add one sentence to the abl_0102 row of results/lm05b_hybrid_pretrain_v1/README.md:18, or to the file list at REPORT.md:746:
  - "smoke_0102.py（0bf26072543f57ef）和 verify_off_0102.py（bc39930d64e1a7a3）是容器里的版本；实例上的这两份上传时没有记下 sha256（runbook_0102.md 第 6 步没有核对记录），decisions.md 12:25 条的“Runbook steps 1 to 10 passed”对这两份没有哈希为证；它们在实例上的输出 records/smoke_0102.json、verify_off_0102.txt 与这两份脚本的输出格式一致。"
  - Optionally, put the same sentence in the next container-side decisions entry.

**m11. The trial package is not yet the final one.**
- It lacks this report, which the results README lists in the 01-02 red-team list.
- Its PDF is still the 01-01 export: 7b0cb50df09b3005, 4,821,822 B, the same as in ca9a5eb. In the rehearsal the commit therefore changed 123 files, with no PDF change.
- The scan used grep -I, which skips binaries, so the new PDF was not scanned.
- Fix:
  1. Copy this report into pkg_v4/results/lm05b_hybrid_pretrain_v1/agents/redteam/.
  2. Export the PDF (m1).
  3. Rebuild with mk_pkg_0102.py against the ca9a5eb checkout. Expect 125 files, with a PDF that is not 7b0cb50df09b3005.
  4. Scan the new PDF's text (pdftotext) with the same patterns.
  5. Write the push block from pushblock_0101.zsh with ca9a5eb, lm05b_update_0102 and the new 16-hex prefix.
- Keep the commit message free of `#`, `!` and `$`. I tested this under zsh -f -i: one ASCII `!` inside the double-quoted text makes the whole block a parse error, so nothing runs. That is safe, but the user would see only "parse error".

## What was verified (no finding)

1. **REPORT.md header and conclusions.**
   - The title and the machine, stage and code lines (3–6) are correct. "共 6 组 tiny 运行" on line 5 is right.
   - Conclusion 29: s1 −0.006651, a +0.000619, b −0.000147, tps 0.714, c −0.006504, c − 0.155d −0.0054, kda 0.832 of base, c time-adjusted +0.007779.
   - Conclusion 30:
     - m1 −0.023593, 7.10 × the threshold, domains −0.022 to −0.025;
     - m1/m2 0.8416, m3 +0.004442, compute 1.4514×, both compute-adjusted m3 below −threshold;
     - moe tps 0.6926 of base, break-even 0.7376 and 0.7134, i.e. 6.5% and 3.0% faster.
   - Conclusion 31 matches 16.3.
2. **Section 16 against the records.** All 16.1 and 16.2 table values, domains, last-3 values, tokens/s, comparisons, time and compute adjustments, and the curve claims match (cells above). In particular:
   - Durations: moe 16:12:33 to 18:13:20 is 2:00:47; dense3 16:13:46 to 18:00:46 is 1:47:00.
   - Smoke: moe 0.7839 and dense3 0.7790 of base, so "0.78" is right.
   - Tokens per non-embedding parameter: moe 13.037, base 25.689, so "13 个（基线 26 个）" (line 723) is right.
   - Parameter counts: 72,485,216 to 110,266,720, i.e. "7,250 万到 1.1 亿"; "116 万" is kda − base = 1,161,168.
   - Proxy size: 130,115,160 non-embedding, 3e9 tokens.
   - Routing: 7 passes, last max 0.129 and min 0.121.
   - Speed after dense3 finished: 143,871 against 143,692.
   - The registered readings are applied as registered (decisions.md 12:25, 16:12 and 16:26).
   - The Cerruti numbers at line 613 match the paper's result tables.
   - The readings are honest except I1 (and m4). The equal-compute reading is worded as an estimate. The throughput break-even is labelled untested. The scale limits are stated.
3. **Figures.** Figure 11 equals /tmp/figtest/fig11_test.png by eye (3 px wider). All values in panels a–d match the JSON. Figure 10 still matches the 16.1 text: 207k/195k/173k/148k at ×1.00/0.94/0.83/0.71, and the final-step values.
4. **READMEs.**
   - The container pytest log says "149 passed, 15 skipped", run on /home/claude/moe_0102/repo. That tree equals the packaged code tree except the READMEs and decisions.md.
   - The instance log records/pytest_moe_0102_summaries.txt says "162 passed".
   - The verify_off statements match the records:
     - verify_off_0102.txt: default and kda state, names, n_params and logits identical;
     - verify_off_moe_0102.txt: also 'train', which includes the gradient sha (verify_off_moe_0102.py:46–53), for default, kda and gdn2.
   - README_en.md and README.md give the same 01-02 summary and the same option descriptions.
5. **Package.**
   - Scan results:
     - 0 files with the fixed instance identifiers;
     - 0 GPU UUIDs (gpu_readings masked);
     - 0 token, xsrf or IP:port values;
     - URL hosts: arxiv.org 8, pytorch.org 4, github.com 2, docs.pytest.org 1.
     - The GPU field in smoke JSONs is only the model name.
   - No package file is byte-identical to any of the 799 files under /home/claude/sync. The sync paths in endrun_0102.md and superseded/endrun_0102_v2.md are container path mentions.
   - Both decisions.md copies equal the container's final one (da2fc01a31d59387).
   - Records referenced but not packaged are instance-only, as the README says: moe_routing_0102.json, pytest_moe_0102.log and analyze_partial_dry_0102.txt.
   - update_reports_index.py (c978e55e004c8c15):
     - Its note text equals the 01-01 one, so "note already present" holds.
     - Two runs on ca9a5eb's reports/README.md give the same file (6826b580ca56d8c5).
     - On a file without row 06 it exits 2 and leaves the file unchanged.
6. **Push plan.** I took the 01-01 block with ca9a5eb, lm05b_update_0102 and ca06c1c482ae90c4 substituted and ran it under zsh -f -i (interactivecomments off) on my copy of the rehearsal. ca9a5eb is the head of the container's GitHub checkout, fetched 17:24 today.
   - **Main path.** The real package was named "lm05b_update_0102 (1).tar.gz", with a 4-byte junk file as the last glob match; the (N) glob and the sha guard picked the right one.
     - The block printed "Already up to date.", "row 06 on line 12; note on report 06 already present", ca9a5eb..1340715 and 推送完成.
     - The tree is clean and the updater was not left behind.
     - All 123 package files are tracked, with none ignored, and the two paths equal pkg_v4 file for file.
   - **Refusal path** (closes 01-01's m2). The remote had row 06 removed; the updater refused with rc 2, set -e stopped the subshell, and nothing was committed or pushed. A re-run stops at the clean-tree guard ("这三个目录里有未提交的改动，先别解包").
   - The block has no `#`. The updater has its own line. Line 4's message already covers a failed final push.
