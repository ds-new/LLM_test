# Red team check 20:45: second GitHub upload (report PDF, index updater, coordinator records)

Standing red team, task rt2045. Start 2026-12-31 20:38:07 +08, end 2026-12-31 21:03:08 +08.

How this was done:
- Container only. I did not touch the instance or the browser.
- I modified no file except this report. My scratch is my own folder /tmp/rt2045:
  - x/ is the extracted package;
  - sim/, sim2/ and sim3/ are git simulations of the push block;
  - rebuild/ holds a re-export of the PDF.
- Tools: tar, sha256sum, pdftotext, pdfimages, pdftoppm, pdfinfo, PIL (pixel decode), git and zsh 5.9 for the simulations, and Python for the scans and counts.

Files:
- **Package.** lm05b_upload_v2.tar.gz, sha16 ac832caa9cba5c29 as stated: 947 tar entries, 874 files. Its top level is lm05b_hybrid_pretrain/, results/, reports/ and update_reports_index.py.
- **PDF.** reports/06_…实验报告.pdf, sha16 27543b66fe63ef63: 4,120,464 B, 37 pages, A4, CreationDate 20:36:19 +08.
  - s2030/out/ also holds an older 20:25:54 build (8014404dfcd497e5), qdf_check.pdf and pw_test.pdf. None of them is packaged.
- **GitHub state.** The clone /tmp/rh/gh.8ILH is at 84aab59 and has 710 lm05b files, equal to /tmp/rh/gh_files.txt.

## Counts

**0 blocking, 0 important, 8 minor.**

Nothing must stop the upload:
- The PDF reproduces REPORT.md faithfully.
- The counts and hashes hold, except the instance-only list in m3.
- The privacy scan is clean.
- On a simulated repository at 84aab59, the push block does what it should.

Two minors (m1, m2) are cheap hardening of the push block. The rest are wording and selection fixes.

## Minor

**m1. The push block cannot be re-run after a failed push.**
- Evidence, /tmp/rt2045/sim: a bare remote at 84aab59 with a pre-receive hook that rejects.
  - Run 1: the push was rejected, exit 1, and local main was 1 ahead.
  - Run 2, with the hook removed: the updater said "note on report 06 already present". Then `git commit` printed "nothing to commit, working tree clean", and `set -e` left with exit 1 before `git push`. The remote stayed at 84aab59.
- A push can fail on expired credentials, the network, or the remote moving between pull and push. After any of these, pasting the block again never pushes.
- Fix: replace the commit line with `git diff --cached --quiet || git commit -q -m "…"`, so that `git push origin main` always runs. Or tell the user that after a failed push they should run only `git push origin main`.

**m2. The push block has no guard against upstream lm05b changes or a dirty working tree, and its conflict check cannot fire.**
- **Evidence, /tmp/rt2045/sim2.**
  - An upstream commit f424483 added a line to results/lm05b_hybrid_pretrain_v1/README.md.
  - The block pulled it (fast-forward) and tar overwrote the README. Commit 56b982a dropped the line.
  - The block exited 0 and printed "推送完成".
  - The same applies to decisions.md and every other packaged path. Also, `git add -A … reports` commits any stray local file under the three paths.
- **The unmerged check is ineffective.** It runs after `git add -A`, which marks conflicted paths inside those folders as resolved, so it can never fire there. In practice `git pull` already stops on a conflict (set -e), so the check is redundant rather than harmful.
- **Fix: two guards, and move the check.**
  - Before the pull: `[[ -z "$(git status --porcelain)" ]] || { echo "工作区有未提交的改动，先别解包"; exit 1; }`
  - After the pull: `git diff --quiet 84aab59 HEAD -- lm05b_hybrid_pretrain results/lm05b_hybrid_pretrain_v1 || { echo "远端改过 lm05b 的文件，先别解包"; exit 1; }`
  - Move the unmerged check before `git add`, or drop it.
  - reports/README.md needs no guard: the updater replaces only row 06 and keeps upstream edits to other rows.

**m3. The 20:35 entry's "130 … exist only on the instance" and its split need correcting.**
- The list (/tmp/rh/instance_only.json, 130 names) reproduces the stated split 55/33/19/7/16. But:
  - **Three entries are not instance-only files.**
    - status_history.json: the documents say status_history.jsonl, which is agents/status_history.jsonl in the package.
    - check_1820_chainA-D.sh: this is a range in decisions.md. agents/check_1820_chainA.sh through chainD.sh are all in the package.
    - update_root_readme.py: the 19:00 package's updater. It is in the container (/home/claude/upload_pkg/update_root_readme.py) and was deliberately kept off GitHub.
  - **One entry is misnamed.** expected.sh is a cut-off "expected.sha16".
    - The upload_a25000 copy is in the package as coordinator/check_outputs/expected_a25000.sha16 (01b55b94903d0a2c).
    - The upload_a24000 copy is not in the container.
  - **Three have container copies whose sha16 the package records.**

    | Name | Container copy | sha16 | Recorded in |
    |---|---|---|---|
    | logit6_24000_24500.json | /tmp/ana1245/inst | d30a00bddf5bd73c | analysis_a25000.md, reports/2026-12-30_1245.md |
    | start_a24000.log | /tmp/ana0835/inst and /tmp/rt0835/inst | 75fd93732d999faf | redteam/rt_check_0835.md |
    | start_a25000.log | /tmp/ana1245/inst | a8b34ca84c8d4c53 | redteam/rt_check_1245.md |

    Two more are probably genuine copies, but their hashes are not recorded: logit6_24000_25000.json (/tmp/ana1245/inst) and ab6_2240_vars.txt (/tmp/ana0835/inst2240).
  - The other /tmp hits are synthetic test beds and do not count: /tmp/dd0930_t, /tmp/rt201, /tmp/relay_v2_tests, /tmp/rt1415/sim and the pytest folders.
- **Corrected count.** 127 names: 54 JSON, 33 logs, 19 GPU readings, 7 wandb packs and 14 others. Of these, 124 have no verified copy outside the instance (122 if the two probable copies are genuine).
- **The 146 total depends on how names are extracted.** My path-aware extraction over REPORT.md, the results README, the two code READMEs and decisions.md gives 182 missing basenames.
  - These include 128 of the 130. The two it does not produce are the cut-off names.
  - My 54 extra names are patterns (e.g. *_wandb_latest.tar.gz), generic names or third-party code.
  - So the 146/16 split cannot be checked exactly, but it hides no instance record.
- Fix: the entry is not yet on GitHub or the instance, so correct it before the push. For example: "127 file names … are not in the package; at least 122 of them exist only on the instance (55 → 54 JSON, 16 → 14 others)".

**m4. Results README closing note: the wandb count and the instance state.**
- **The wandb count.**
  - "以及三个 wandb 离线包" disagrees with the entry's "7 wandb packs".
  - The three are the project packs: lm05b_wandb_latest, lm05b-ablations_wandb_latest and lm05b-ablations-1231_wandb.
  - The four relay archives, wandb_offline_20261229_223532 through _20261231_032903, are also on the instance.
  - decisions.md records two of the three project packs as downloaded through the built-in browser to the user's Mac: lm05b_wandb_latest at 12:16:14 and lm05b-ablations-1231_wandb at 17:02:00. Their arrival is not confirmed.
- **The instance state.**
  - "12-31 补传时实例没有开机" states as fact what the evidence only suggests: the platform returned 404 on every Jupyter path at 20:19, 20:21 and 20:22.
  - The entry hedges this ("appears to be shut down").
- Suggested text: "…以及 wandb 离线包（三个项目包，其中 lm05b 和 lm05b-ablations-1231 两个已在 12:16、17:02 经内置浏览器下载到用户的 Mac；另有接力留下的 4 个 wandb_offline_*.tar.gz）。12-31 补传时实例连不上（20:19 起平台对所有 Jupyter 路径返回 404，看起来已关机）；开机后可以补上。"

**m5. Four descriptions say "每次" (every time) where the records cover only part.**
- **Report history.**
  - The wording is in the results README row ("报告与本说明每次修改前的全文（23 份）") and in coordinator/README.md.
  - All 23 saved before-versions in /home/claude/sync are packaged and correctly dated: 16 REPORT and 7 README, 12-28 18:20 to 12-31 19:00.
  - But REPORT.md was also edited at the 12-30 08:35 and 12:45 checks and at the 12-31 07:20 check, with no before-copy saved:
    - upd_report_0835.py, upd_report_1245.py and upd_report_0720.py replace the 更新时间 values 06:20, 11:15 and 14:30;
    - REPORT_before_1230_0430 says 02:46, and the next saved copy, REPORT_before_1231_1245, says 08:30;
    - README_before_* stops at 12-30 04:30.
- **check_prompts, "每次定时检查发出的提示原文".**
  - The 14 prompts cover 12-28 14:15 to 12-30 16:50, plus 6 reminders on 12-31.
  - agents/reports/ has 29 earlier reports (12-25 14:10 to 12-28 10:10), and none of them has a saved prompt.
- **redteam_briefs, "每次交给红队子智能体的审查材料".** There are 15 rt_brief files for 43 red-team records in agents/redteam/.
- **check_outputs/exports, "每次检查…".** There are 11 files.
- Fix: say "保存下来的", or give the date range. For example: "报告与本说明保存下来的修改前全文（23 份；12-30 06:20、11:15、14:30 三版没有留底）" and "12-28 14:15 起每次定时检查的提示原文".

**m6. The category lists in coordinator/README.md are incomplete.**
- "这里收了六类" lists six categories, but the table has seven folders. proposals/ is missing from the list.
- "没收的有三类" names drafts, transport copies and duplicates. The left-out set also contains:
  - the report- and log-editing scripts (19 in all): upd_report_*.py and variants (13), fix_report_0835.py, rt_fix_report.py, edit_report_1900.py, edit_decision_1900.py, edit_reminder_2240.py and mk_reminder_1045.py;
  - osr/test_osr_indep.py and s2240/scan_pkg.sh;
  - .pyc caches;
  - the 19:00 package tarball;
  - third-party open-sci-ref code.
- The entry's "Left out:" sentence has the same gap.
- Fix: add proposals to the list, and either name these items as left out or package them (m7).

**m7. Selection: two kinds of genuine record are left out.**
- **osr/test_osr_indep.py** (4,588 B).
  - This is the container test that checks the independent forward in the packaged agents/check_1600_osr_sanity.py against open-sci-ref's own modeling code. It covers MHA and GQA and includes a negative control.
  - It is the same kind of record as did201_0830/selftest/, which is packaged.
  - Its inputs (osr/src/*.py) are third-party code and are rightly left out.
- **The 19 editing scripts from m6.** Together with REPORT_before_1230_0430.md, they are the only trace of the three unsaved intermediate REPORT.md versions (m5).
- Suggestion: package both under coordinator/, masked (e.g. tools/test_osr_indep.py and superseded_scripts/report_edits/), or name them as left out.
- **Everything else left out checks out** (my scan: 359 of 728 sync files are not in the package by content):
  - All 14 earlier decisions.md copies are byte prefixes of the packaged decisions.md after masking.
  - Every entry staging file appears in it verbatim, with two kinds of exception:
    - drafts that have a _final twin;
    - s0235/dec_0420.md, which differs from the 04:20 entry by one two-character fix.
  - The values in desc_part1–3.json and dd300_fp32_wrapper.json all appear in cloze_0900/records/desc_cloze_summary.json.
  - README_results_before_2110.md equals GitHub's results README.
- **Nothing is included that should not be.**
  - rt1415/REPORT_DRAFT and DECISIONS_DRAFT are drafts, but they were review inputs and are labelled as such.
  - No third-party code was added.

**m8. The export-time label is ahead of the build.**
- The byline and NEW_ROW say "本份导出于 2026-12-31 20:40". The PDF's CreationDate is 20:36:19 +08. The time is passed in as argv[3], so it was written ahead.
- Provenance is fine. I re-ran the packaged tools/export_report_pdf.py on my copy of the package with the same arguments (at 20:57:48):
  - the result matches the packaged PDF byte for byte, except the 8 bytes of CreationDate/ModDate;
  - the tool reported 19 links rewritten, 0 targets not found, and 8 images with none failing to load.
  - So build_pdf.py's 20:37:11 mtime, after the PDF, does not matter.
- Fix: none needed, or write "20:36" in both the PDF and NEW_ROW (the PDF would need a rebuild). This is cosmetic.

## What was verified, item by item

**(a) The PDF against REPORT.md.**
- **Text order (pdftotext).**
  - All 24 headings are in order. Heading 12 shows "1231" only because pdftotext joins a line-end hyphen.
  - All 26 numbered conclusions are present.
  - All 14 tables are present with their 96 rows. Two first-cell misses are column interleaving in wrapped cells, not lost text.
  - All 8 captions are present, and the last line "见 README.md。" is there.
- **Figures (pdfimages).** 8 images, on pages 7, 8, 11, 12, 16, 26, 27 and 35, in order.
- **Layout (pdftotext -bbox, all 37 pages).** Every word lies between x = 48.0 and 551.0 pt on the 595.92 pt page, so nothing is cut at the edge.
- **Rendered pages.** I looked at pages 1, 7 (the 10-column table), 29 (13.3), 33–34 (the 13.6 table, header repeated after the page break) and 36 (13.7). The tables fit and nothing is clipped.
- **Byline and footer.**
  - The byline links to the REPORT.md blob on GitHub.
  - The footer reads "lm05b 实验报告 … N / 37".
  - The PDF title is REPORT.md's H1.
- **Links.** There are 21 link annotations, 20 distinct, all on github.com/ds-new/LLM_test/{blob,tree}/main/…:
  - 19 rewritten body links plus the byline link;
  - one wrapped link has two rectangles.
- **Metadata.** No other metadata beyond the HeadlessChrome creator string.

**(b) Claims and counts.**
- **710 GitHub files.** Equal to the clone's tracked lm05b files. Use `-c core.quotePath=false`; with quoted paths, ls-files gives 707.
- **164 added.** 146 coordinator + 13 did201_0830 + 2 desc_queue + 1 CSV + 1 PDF + 1 updater.
  - The updater is deleted before `git add`, so the commit is 163 added + 3 modified (results README, decisions.md, reports/README.md); simulation sim3 confirms this.
  - Use 163 + 3 when describing the commit.
- **146 coordinator files.** README 1, check_outputs 50, check_prompts 20, proposals 1, redteam_briefs 26, report_history 23, superseded_scripts 21, tools 4.
- **29 skipped duplicates, all genuine.**
  - 23 match GitHub files by content.
  - The other 6 I rebuilt. l03x_v2.sh equals agents/check_a25000_l03x.sh. The five joined "_prompt.txt" files equal agents/redteam/rt_check_0200, 0600, 1010, 2155 and 1750.md: they are transport parts of the red-team records, not briefs.
  - /tmp/rh/pkg_hashes.txt has 729 lines, 28 of them hashes that are not GitHub files (GitHub has 701 distinct). This is harmless here.
- **19 rewritten links.** All targets exist, in the package or the clone.
- **Hashes.**
  - did201_0830: ecf477c48c67e2a0, 61173511f61a414e and 40b6c52cf0779a79.
  - desc_queue v2 3984981bc5cdaa5f and v1 1bc038a48066e325.
  - anneal_train_curve.csv 82f68e45bcf461e1: 573 rows from step 22890 every 10 steps. Its columns match the README's description.
  - "9 个数据源" is 5 stage-1 sources plus 4 anneal sources in check_0830_copy201.py.
- **update_reports_index.py**, run on a copy of GitHub's reports/README.md:
  - it changes only line 12 and adds line 17, and row 06 keeps 5 columns;
  - a second run gives the same file;
  - the HEAD after simulation sim3 equals this output.
- **NEW_ROW facts, against REPORT.md.** All hold:
  - single-card MFU 13.0% → 41.1%, two cards 38.1%;
  - 64K vocabulary, GDN : attention 3 : 1;
  - 24.0B + 6B = 30B tokens;
  - the layer-0 decay;
  - DataDecide-300M parity, not robust;
  - the 201 documents plus zh/code/math;
  - 5 ablations.
- **NEW_NOTE paths.** All exist.
- **20:35 entry.** Every claim holds except the 130/split (m3). In particular:
  - the 8 figures are pixel-identical (PIL decode) to the latest saved copies in the Claude Science work folder;
  - the only byte difference is a 5,758-byte C2PA chunk in the saved copies, which the packaged copies, equal to GitHub's, do not have.

**(c) Privacy and masking.**
- **Byte scan of the 164 new and 2 changed files.** No instance host or ID fragment, the instance's port, a container work path, an IP:port, a token, an e-mail address, a UUID or a Mac home path.
- **PDF.** The text and the link targets are clean. The only path in the text is /root/autodl-tmp/envs/lm05b, which is already in REPORT.md.
- **No chat transcripts or other personal data.**
  - The account names in the new files are already public on GitHub.
  - Container paths (/home/claude/…, /tmp/…) appear in the briefs, as they already do in published files.
- **Masking.** 15 files. In each, exactly one line changed: the identifier list in the "重新打包、扫描机器标识（…）" instruction became 〈机器标识清单〉, and the xsrf alternative became 〈xsrf〉.
  - The output reproduces the masks exactly.
  - No hash or number was touched, and no placeholder sits next to a hex character.
  - The meaning, which scan was asked for, survives through the README's placeholder list.
- **The container work path in the two GitHub files.** agents/redteam/rt_check_2155.md and rt_check_0200.md contain /root/claude-science-work/claude-<id>/.cache/…
  - This is not a problem. It is a scratch folder of the analysis sandbox, not the instance, and holds no credential or personal data.
  - It has been public since 19:45 and stays in git history anyway, and decisions.md does not cite the files' current hashes. Leave them as they are.

**(d) Selection.** See m6 and m7.

**(e) The push block (/tmp/rh/block_v2.zsh).**
- **Happy path (sim3).**
  - Setup: a bare remote at 84aab59, with the package saved as "lm05b_upload_v2 (1).tar.gz".
  - The block exited 0. The commit was 163 A + 3 M, and the working tree was clean afterwards.
  - All 873 packaged files are byte-equal in HEAD.
- **Other conditions checked:**
  - No package path is ignored by .gitignore (check-ignore over all 874 paths), and .DS_Store is ignored.
  - None of the 710 existing files changes mode, and all new files are 644.
  - The tar's top level touches only the three added paths and the updater.
- **Reasoned failure modes, all safe:**
  - A pull conflict exits before extraction, leaving the merge state for the user.
  - If the updater refuses (exit 2), the extracted files stay uncommitted, and a re-run is safe once the cause is fixed.
  - A missing package gives the "没找到新包" message.
  - In bash, the (N) glob is a parse error, so nothing runs.
- **Proven conditions.** python3, shasum, the Chinese file names and the paths in ~/Downloads/LLM_test all worked in the 19:45 push. The 4.1 MB PDF is far below GitHub's limits.
- **Unsafe modes found:** m1 and m2.
