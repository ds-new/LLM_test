# Red-team brief, 2026-12-31 12:35: proposal v3 scripts (code, math and Chinese half of framing (c))

The user adopted proposal v3 at 12:13 (agents/decisions.md entry "2026-12-31 12:20 user decisions", dec_1220_add.md
4fac5d58ee0476df; decisions.md ac1ad3ac3bb98343 on both sides). The proposal is
/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/proposal_c_code_1245.md (a43ea402426286ae). Nothing of
it has run. Review three new scripts before any of them runs on the instance.

## Rules for you (unchanged)

GET only through `getn` (cache no-store); no instance writes, no terminal, no `sh2` or `put`; never overwrite `JT`,
`getn`, `sh2`, `put`; your globals start with `rt1235_`; each browser_repl call under 45 s; no instance URL or host name
in your record. Write your record to /home/claude/sync/s1230/rt_check_1235.md (blocking / important / minor, with file
and line evidence, and the list of reads with times). Blocking here means: the script must not run as written.

## Files (container, /home/claude/sync/s1230/)

- `c3sel_1230.py` (d2c5017843f75aef): selection of 201 clean val documents per domain (code, zh, math): exact-copy test
  of check_1010_did201.py against every train shard of the nine sources, fixed-seed draw, decoded-text bytes and sha,
  descriptive language/LaTeX/CJK distribution. No model, no score.
- `c3score_1230.py` (bdd582ad53c454ec): bits/byte of one model on one domain's 201 documents, CPU fp32: ours along
  check_1010_did201.py / check_0930_score201.py; references along check_0140_dd201.py's text path ([EOS] + the
  reference tokenizer's ids of our decoded text, cut at 2048) loaded with AutoModelForCausalLM (fp32, use_kernels=False,
  trust_remote_code only when asked). `--english32` checks the path on the first 32 English sel_clean documents against
  saved values: ours against did201_0830_step28612.json (bit-identical), DataDecide-300M against
  dd201_0140_datadecide-fwedu-300m_step45787.json (<= 0.05 nats per document).
- `c3pair_1230.py` (78b08ff60a966588): pairs, standard errors, bootstrap, the criterion (code and math: step28612
  against Pythia-410M step143000, advantage when the 95% upper bound with B fixed is below 0) and the descriptive rows.

My container tests (fake tree under /tmp/c3t: planted exact copies in code_anneal, zh_fineweb_edu_score4 and finemath,
a near copy, a short document; a tiny random GPTNeoX; a mock lm05b package): copies found per source and never
selected; the reference and ours paths run; the English check passes on equal values and fails (exit 1) on a 1e-3
change; overwrite and argument refusals exit 2; the pair refuses missing criterion files and lists missing descriptive
ones. You may run your own tests on copies in /tmp.

## Compare against (container copies)

- /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/check_1010_did201.py (b3e70d973d1f7f54) and
  check_0140_dd201.py (6615cb3fe11e5ed1); /home/claude/sync/s0830/did201/check_0930_score201.py (61173511f61a414e).

## Instance files you may read (GET)

- autodl-tmp/data/tok/<source>/meta.json for the nine sources (fineweb_edu, zh_fineweb_edu, code, finemath, wiki,
  fineweb_edu_score4, zh_fineweb_edu_score4, code_anneal, finemath4).
- autodl-tmp/models/pythia-410m/step143000/config.json, step14000/config.json, main/tokenizer_config.json and
  special_tokens_map.json; autodl-tmp/exports/dd300m_step45787/config.json and SOURCE.json;
  autodl-tmp/models/refs/osr001-0.4b-dclm_iter8000/config.json, tokenizer_config.json, SOURCE.json, and the same for
  osr001-0.4b-nemotron-hq_iter8000; autodl-tmp/lm05b_agents/check_1415_ddconv.py (the 12-28 conversion the 01:40 path
  used) and cloze_0900/env_0900.sh (the clean wrapper the runs will use).
- autodl-tmp/lm05b_agents/did201.json, did201_0830_step28612.json, dd201_0140_datadecide-fwedu-300m_step45787.json.

## Run plan (CPU only, nice 19, 3 threads, beside the ablation queue; at most two heavy CPU jobs)

1. `c3sel_1230.py` once (through env_0900.sh cpu). Its output (c3sel_1230.json: copy rates by source, the 3 x 201
   documents with their hashes, the distributions) is registered with its hash in decisions.md before any score.
2. English checks: `--english32` for ours step28612 and for DataDecide-300M (hf:exports/dd300m_step45787 with its
   tokenizer.json, name datadecide-fwedu-300m_step45787).
3. Scoring, two jobs at a time, criterion first: ours step28612 and Pythia step143000 on code, math, zh; then the
   descriptive rows (avg_last4, s1_22889, Pythia step14000, DataDecide-300M, open-sci-ref dclm and nemotron-hq iter8000
   with --trust-remote-code).
4. `c3pair_1230.py`.
Command lines must not contain the names that abl_1231.sh's process check matches (lm_eval, run_cloze_0900,
verify_export_0900, export_floor_0900, eval_model); the launch goes through ../cloze_0900/env_0900.sh.

## Questions

1. Fidelity to proposal v3 as adopted (documents, criterion model and reference, descriptive references, Chinese
   wording, statistics, CPU-only). Anything the proposal fixes that the scripts do differently?
2. Selection: the copy test and its prefilter, all val documents (not only an eval range), the seeds, the decoded-text
   bytes, the 1024-token cut, what the distribution can and cannot show.
3. References: the EOS prefix and the 2048 cut for each reference (Pythia, DataDecide export, open-sci-ref), the
   tokenizer each uses, trust_remote_code for open-sci-ref, use_kernels and offline settings under env_0900.sh.
4. The English checks: what each validates, and whether the tolerance is right.
5. The pair: the standard errors, the verdict rule and wording, the handling of missing files.
6. Resources and safety beside the ablation queue (CPU, memory, disk writes, the process-check names).
7. What must be registered before scoring.
