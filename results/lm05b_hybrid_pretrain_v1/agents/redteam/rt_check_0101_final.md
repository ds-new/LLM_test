# Red team check 2027-01-01 20:41: update package, push block, figure 9, PDF, final entry

Standing red team, task rt0101. Start 20:41:02 +08, end 20:48:40 +08.

How this was done:
- Container files only; I made no instance reads.
- Scratch is in /tmp/rt_final/.
- The figure script and the image comparison ran in Claude Science cells: run_rctxhk9274bzkraapm0hg15stx (bash) and run_a3prh4h82aywz38wd3qxct9vb7.

## Counts

**0 blocking, 0 important, 3 minor.** The package and the push block can go out as they are. m1 needs one sentence added where the block is handed over; the block itself need not change.

## Minor

**m1. pushblock_0101.zsh line 4: after a failed push, re-running the block refuses with a misleading message.**
- The guard `git diff --quiet d27dd7b HEAD -- …` compares against HEAD. If line 12 fails (network, sign-in), HEAD already carries the new local commit. Line 2 then passes (the tree is clean) and line 3 says "Already up to date.", but line 4 stops with "远端改过 lm05b 的文件，先别解包" although the remote did not change. The block can never push that commit.
- Fix, recommended: add one sentence where the block is handed over: "如果只是最后的 git push 失败，不要重跑整段，只运行 `cd ~/Downloads/LLM_test && git push origin main`."
- Not recommended: changing HEAD to FETCH_HEAD on line 4. `git pull` does write FETCH_HEAD (main_path.log: "branch main -> FETCH_HEAD"), and the rest of a re-run would be safe: tar re-extracts identical files, the updater is idempotent (update_reports_index.py:6, :27–39), and line 11 skips the empty commit. But the guard would then no longer catch unpushed local commits that touch lm05b files, which the HEAD form does.

**m2. The updater's refusal path is not rehearsed.** The three refusal logs cover a dirty tree, a remote change and a missing package.
- update_reports_index.py:30–33 returns 2 and leaves the file unchanged unless there is exactly one "| 06 |" row and the note is present or placeable. The updater has its own line (8), so under set -e that exit code stops the block before `rm -f` and `git add`. That is correct by reading, but no log shows it.
- After such a stop, the extracted files stay in the tree, so a re-run refuses at line 2. That is the right outcome.
- Optional: one more run against a reports/README.md without row 06.

**m3. Two statements of the 20:36 entry, (2) and (3), I did not re-verify:**
- "19 links rewritten, 0 targets missing" for the PDF;
- "d27dd7b equals the 12-31 package except decisions.md".
The rest of the entry checks out (section 6).

## What was verified

**1. The tarball.**
- lm05b_update_0101.tar.gz: sha256 746ba8546351bab1b0daf5842377f6ddf0c25ad5e385939dea504a8ca879aaa5, 4,759,323 B and 92 files, as stated.
- I recomputed the delta of /home/claude/upload_pkg_v3 against the tracked files of /home/claude/ds-new/llm_test (d27dd7b) under both paths, excluding relay_v2_sim and __pycache__:
  - 970 files against 896: 74 added, 16 changed, 0 removed;
  - the tarball is exactly those 90, plus reports/06_…pdf and update_reports_index.py.
- The 16 changed files:
  - the two code READMEs;
  - the a800x2_anneal.yaml and long_ctx.yaml configs;
  - config.py, loader.py, gdn.py, model.py, flops.py and train.py;
  - launch_stage1.sh, run_train.sh and test_train_e2e.py;
  - and the results README, REPORT.md and decisions.md.
- /tmp/pkgscan0101 equals v3 file for file. Its PDF is 7b0cb50df09b3005, 4,821,822 B.
- **scan_pkg.sh on /tmp/pkgscan0101.** The "fixed identifiers" hits are only:
  - pack_records_0101.sh and its v1, whose own regex contains `_xsrf=`;
  - redteam/rt_check_0101_report.md line 111, the sentence describing that scan hit;
  - decisions.md line 374, "the scan left out one file, pack_records_0101.sh itself (its pattern text contains _xsrf=)".

  Your reading is confirmed: both are descriptions of the scanner, not tokens, and all four files have 0 of the fixed instance identifiers. There are no IP:port, tokens, hf_ names or UUIDs.
- **Nothing from the sync folder and no instance host.** No file contains "/home/claude/sync", and no file names the instance's host, port or container. The URL hosts in the package are arxiv.org (3), github.com (2), pytorch.org (a torch warning), docs.pytest.org and leetcode.com (model output in gen_0101_r2.md). The red-team records mention container work paths (/home/claude/loop0101/…), as before; they are not sensitive.

**2. The push block.**
- It contains no `#`.
- Line 2's guard covers the three paths, line 3 is `--ff-only`, and line 4 checks for remote changes since d27dd7b.
- Line 5 uses the (N) glob and the prefix 746ba8546351bab1, which matches the tarball.
- Line 8 is the updater on its own line, line 9 is `rm -f`, and line 11 skips an empty commit.
- **The main path** (main_path.log). The rehearsal's Downloads held a 5-B junk "lm05b_update_0101.tar.gz" and the real package as "lm05b_update_0101 (1).tar.gz" (4,759,323 B), so the sha guard had to pick the right file. The log shows "Already up to date.", "updated reports/README.md: row 06 on line 12; note on report 06 already present", the push d27dd7b..87a9087 and 推送完成.
- **The result in /tmp/rhv.**
  - 87a9087 changes 92 files. Its two paths equal v3 exactly: 970 files, 0 content differences.
  - The PDF is 7b0cb50df09b3005, the tree is clean, and the updater is neither tracked nor left behind.
  - Row 06 now reads "2026-12-25 起，2027-01-01 收尾（本份导出于 01-01 20:36）", with the loop ablation and the generation test added. The 06 note is unchanged.
- **The refusals.** a.log (dirty tree), b.log (README changed upstream after d27dd7b) and c.log (no package with that prefix) each print their message and stop before extracting.

**3. Figure 9 (e16f29e54f7e93cd, same in the package copy).**
- I2 landed: 9d's title is "L2 的门到第 6000 步后趋平；L1 的门停在约 0.3，通道分化大", and the two bands are labelled "L2 / L1 各通道的最小到最大".
- m9 landed: 9c's title is "L3 与 L2 的距离随训练拉大，最后差 9.6（10⁻³）".
- Panels a and b are unchanged from the version I reviewed at 20:24 and still agree with the §14 text.
- The caption matches the figure (PDF page 41): "5,300 万到 9,200 万参数", the grey band of the two reference seeds, the grey dashed same-seed z-loss line, the gate bands "颜色同各自的运行", and the dashed cooldown line.
- Cosmetic only: where L2's pale blue band lies over L1's orange one it looks grey, but the legend now names both.

**4. The standalone fig9_draw.py (9afb7d19c90dfead).**
- Run from the package tree with `python3 fig9_draw.py /tmp/rt_final/fig9.png`, it takes its paths from its own folder (records/abl_0101_results.json, ../abl_1231/records/abl_1231_curves_compact.json) and exits 0.
- It prints the shares used at REPORT.md:539: mean 0.609 for the middle loop and 0.444 for the full loop, with per-domain values (math 0.91 and 0.61, and so on). It writes 616,940 B (68b758ff1884a4cb).
- The image is 2718 × 2798 against the packaged 2715 × 2798. The mean absolute pixel difference is 0.02, with 2.7% of pixels differing by more than 0.25, which is consistent with a 3 px shift from the tight bounding box and font fallback (Noto Sans CJK SC used; PingFang, YaHei and SimHei warned as missing).
- By eye, all titles, labels, legends, values and curves are the same. It draws the same figure, differing only as its docstring says.

**5. REPORT.md and the PDF.**
- The header reads "更新时间：2027-01-01 20:35（北京时间；终稿）".
- **PDF:** 44 pages, A4, CreationDate 20:36:07 +08, 4,821,822 B, 7b0cb50df09b3005. This matches the index row's 20:36.
- **Pages 36–44 (pdftotext):**
  - §14 starts on page 38 and §15 on page 42;
  - figure 9 is on page 41 (pdfimages: 9 images, on pages 7, 9, 12, 13, 17, 27, 28, 36 and 41) and its caption is there;
  - page 44 ends with the "只在实例上的记录" paragraph;
  - every word on pages 36–44 lies between x = 48.0 and 547.8 pt, so nothing is cut at the edge.
- **The fixes in the text.**
  - I1: "（图 9c；单位 10⁻³ BPB）".
  - m1: "3.8–9.6 倍".
  - m2: "φ ≈ 0.61–0.66", with the references tried.
  - m3: the meaning of φ = 0.46, "约合 2^0.46 ≈ 1.38 份，即第二遍约抵 0.38 个独立的块".
  - m4: "两者的比较对象不同".
  - m5: how G-I3 was adopted.
  - m7: "第一句是循环定义，第二句的定义对".
  - m10: the caption's range.
  - m11: the README row lists rt_check_0101_report.md.
- m6: the entry's reason holds. The package's test_fetch.py has 2 more tests than the instance's (test_parallel_files_give_the_same_shards and test_download_batch_runs_files_at_once_in_order; rt_check_0101.md:124, instance GET 16:44:05), so 124 + 2 = 126.

**6. The 20:36 entry (the last three lines of agents/decisions.md, 6f5771607dfdfeb7 as stated).**
- (1) matches my report: 3333feb1ff8e51f3, "2 read-only GETs" (rt_check_0101_report.md:7 and :122), 0/2/11. The adopted list matches what landed (item 5), and its φ values agree with my recomputation (0.623–0.655 against the reference).
- (2) The figure and PDF hashes, sizes and pages are right.
- (3) 74/16/0 is right, the push block's remote guard is right, and the downloads are pending the user's yes. For the two statements I did not re-verify, see m3.
