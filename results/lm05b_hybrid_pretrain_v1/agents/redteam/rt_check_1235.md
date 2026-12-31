# rt_check_1235: red-team review of the proposal-v3 scripts (code, math and Chinese half of framing (c))

**Reviewer:** standing red team, independent subagent. Brief: `rt_brief_1235.md` (684709e88ae64dd4). Written 2026-12-31, about 12:55 +08.

**Scripts reviewed:**
- `c3sel_1230.py` (d2c5017843f75aef)
- `c3score_1230.py` (bdd582ad53c454ec)
- `c3pair_1230.py` (78b08ff60a966588)

**Compared against:**
- `proposal_c_code_1245.md` (a43ea402426286ae)
- `check_1010_did201.py` (b3e70d973d1f7f54)
- `check_0140_dd201.py` (6615cb3fe11e5ed1)
- `check_0930_score201.py` (61173511f61a414e)
- `check_1415_ddconv.py`, read on the instance

"Blocking" follows the brief: the script must not run as written.

**Method:**
- **Instance reads:** 23 GETs through `getn`, cache no-store, 12:29:41–12:30:40 +08, all HTTP 200 (listed at the end). No instance writes, no terminal, no `sh2` or `put`, and `JT`/`getn`/`sh2`/`put` untouched. New REPL names start with `rt1235_`.
- **Container test:** a byte-level BPE tokenizer in /tmp, to show what decoding a cut token prefix produces (minor m1).

**Result: blocking 0, important 5, minor 10.**

`c3sel_1230.py` can run as written, but I1 should be decided first, ideally inside this script before its one registered run:
- Its copy test and draw match the proposal.
- It is safe beside the ablation queue.
- Nothing in it is wrong.

None of the important items needs a run stopped.

## Important

**I1 (c3sel). The copy test covers whole documents, but only the first 1024 tokens are scored.**
- **What the script does now.** The test hashes the whole document (c3sel 60–77 and 115–130, as check_1010_did201.py 21–37). A val document therefore counts as clean whenever no training document is identical from start to end. The scored unit, however, is only its first 1024 predicted tokens (lines 151–157; proposal line 24).
- **Why that leaves a bias.** Near copies stay in the clean pool and favour us against Pythia, which never saw our corpus. These are:
  - the same page from another crawl;
  - a page whose head is identical and whose tail differs;
  - shared boilerplate at the start.

  This matters most for code. The val split comes from the same parquet files as training, read about 1.9 times (proposal line 11), and the val documents are long relative to the cut: finemath averages 2,103 tokens per document (10,516,030 / 5,000, finemath/meta.json), so most math documents are cut.
- **Fix.** Before `c3sel_1230.json` is registered, measure head copies of the scored unit and register what is done with them (exclude and draw again, or report). One way: for every training document, hash its first 64 tokens (or its first min(L, 1025) tokens) and compare with the val documents' heads.
  - That costs one more pass over the 41.1 GB, with a per-document loop of about 20M documents.
  - The proposal (line 22) fixes only the whole-document test, so this is an addition the user has not decided. Record it as such.
- **Minimum.** If no head test is added, state in the registration that only exact whole-document copies are excluded.

**I2 (wording and descriptive distribution). The "code" source is code-related web text, not source files.**
- **Evidence.** `data/tok/code` has 510 input files `data/train-000NN-of-00510.parquet` (code/meta.json). The repository recorded for it is OpenCoder-LLM/opc-fineweb-code-corpus (status.json, read 11:06 under rt_check_1110). That dataset is OpenCoder's code-related web pages recalled from FineWeb, not repository files.
- **What the proposal says.** It calls the split "自然代码" and reasons about licence headers, vendored files and forks (line 11).
- **Consequences:**
  - The code half measures bits/byte on held-out pages of our own code-web source. That is an in-distribution test for us and not for Pythia, which saw GitHub and Pile-CC but not FineWeb.
  - The claim must be worded that way, not as "code" in general.
  - pygments' `guess_lexer` on prose with snippets (c3sel 159–167) is a weak hint at best, and there are no file extensions to list (proposal line 23).
- **Fix.** Correct the description and the wording before results. Make the distribution say what it can show: a code-likeness share (for example, lines with code punctuation) and the lexer guess as a hint. Better still, add a short text preview of each selected document to the output, so a person can look at the texts before scoring, as the proposal asks.

**I3 (c3score, c3pair). References cut at 2048 tokens score only part of the text, but B counts all of it.**
- **What happens.** c3score feeds a reference [EOS] + ids cut at 2048 (lines 190–193) and records `cut` (196, 205). c3pair ignores `cut`: `compare` (59–77) divides every NLL by the full byte total.
- **Effect.** For a cut document, the reference's NLL covers only a prefix of the text, so its bits/byte is understated. All five references use 50K GPT-NeoX-family vocabularies (Pythia and open-sci-ref: eos 0, vocab 50304; DataDecide export: eos 50279, vocab 50304; configs read 12:30). On Chinese they need far more tokens than ours, so most zh documents that reach 1024 of our tokens will be cut. The zh descriptive rows would then compare our full text with a fraction of theirs.
- **Code and math.** Cuts should be rare there. In the criterion pair they would favour the reference, which is the conservative direction, but this is not checked.
- **Fix, registered before scoring:**
  - Score cut documents in overlapping windows (for example, 2048 tokens with a 1024 stride, the continuation scored with at least 1024 tokens of context). Alternatively, exclude cut documents from both sides of that pair and report n.
  - c3pair must print the cut counts per pair.
  - The criterion pairs must have 0 cuts, or the registered rule must apply.

**I4 (c3score). The criterion reference path has no independent check.**
- `--english32` validates our path (bit-identical with did201_0830_step28612) and the generic HF path for the DataDecide export (≤ 0.05 nats per document against dd201_0140; lines 216–228). The 0.05 tolerance is about 2.5e-5 of a document's roughly 2,000 nats; a wrong EOS, RoPE or tokenizer would miss it by orders of magnitude.
- The criterion reference, however, is Pythia: `GPTNeoXForCausalLM` (fp16 weights loaded as fp32), the `tokenizers` library on main/tokenizer.json, and EOS id 0. Nothing checks that path.
- **Fix, before the criterion runs:**
  - (a) Tokenization: the `tokenizers` ids must equal `AutoTokenizer.from_pretrained(main)(text, add_special_tokens=False).input_ids` on all 603 texts.
  - (b) Loss alignment: the script's summed CE must equal HF's own `labels=` loss × (n − 1) on a few documents.
  - (c) The EOS id from the config must equal the tokenizer's `<|endoftext|>` id.
- lm_eval cannot be used for this before about 16:45, because abl_1231.sh's process check matches it.

**I5 (c3pair). The criterion files are identified only by their names.**
- `load` (45–56) checks the selection hash, the documents and the bytes. It does not check what produced the file.
- Compare check_0930_score201.py's pair, which refused a main file not scored from the registered checkpoint with the registered model.pt size and time (lines 83–84, 391–401), and refused files from another script version or environment.
- **Fix: c3pair should refuse unless:**
  - `c3_{code,math}_step28612.json` names runs/a800x2_anneal/ckpt/step_00028612, with the registered model.pt sha;
  - `c3_{code,math}_pythia143000.json` names models/pythia-410m/step143000 and main/tokenizer.json, with their hashes;
  - every file's `script_sha16` equals the registered c3score hash;
  - the two English checks passed.

## Minor

- **m1. A cut can end in U+FFFD.** Decoding a cut byte-level token prefix that ends inside a multi-byte character gives U+FFFD (3 bytes). My container test with a small byte-level BPE showed it. Effects:
  - The registered text and bytes then end in "�" (c3sel 154–155).
  - The references must predict that character, while ours predicted the real partial tokens: a small bias in our favour.
  - It is likely only for zh and rare for code and math.

  c3sel should record `text.endswith("\ufffd")` and `text.count("\ufffd")` per document, and the registration should state the rule (for example, cut every model back to the last whole character).
- **m2. Duplicates within the val split are not removed.** Two identical clean val documents can both be drawn (lines 141–149). Drop repeated hashes before the draw.
- **m3. The descriptive distribution is unreliable in places:**
  - pygments may be missing from lm05b_eval, in which case every document is "unknown" (lines 134–137). Record pygments' availability and version.
  - The LaTeX pattern's bare `\$` (line 45) also matches money amounts, which are common in finemath word problems. Report `$…$` pairs separately.
- **m4. The tokenizer is not checked against the data.** c3sel records the tokenizer's sha16 (line 133) but does not compare it with `tokenizer_sha256_16` (76bd3004e0a09566), which every meta.json carries.
- **m5. The DataDecide path deviates from the proposal.** The proposal fixes check_0140's conversion path via check_1415_ddconv (line 37). c3score instead loads the HF export `exports/dd300m_step45787` (`LlamaForCausalLM`, fp32) with `AutoModelForCausalLM`, and the English check is what ties the two together. Register this as a deviation.
- **m6. The open-sci-ref references are weak, and their tokenizer needs confirming.**
  - Both run names give `warmup-25000` and `global_bs-1000_context-4096`, so iter 8000 (about 32.8B tokens) is still in warmup: not decayed, LR below peak. Say so in their descriptive rows.
  - The dclm run names `tokenizer-GPT-NeoX-2`. Confirm which `tokenizer.json` is passed for each and that the file exists; the folders list only `tokenizer_config.json`.
- **m7. The scan's IO priority is not set.** The scan reads all 82 train shards, 20,554,618,448 tokens (41.1 GB of uint16, shards up to 250M tokens), beside the two training runs. nice 19 does not lower IO priority under the mq-deadline/none schedulers used for NVMe. Add `ionice -c3`. Memory stays under about 1 GiB, since the largest per-shard array is a 250 MB boolean.
- **m8. Multiplicity.** Two criteria (code and math) each use a one-sided 2.5% bound with no multiplicity adjustment. State this in the result.
- **m9. Small adaptive bias.** The val files overlap the evaluation windows that decided the anneal A/B arm. One binary choice gives a negligible adaptive bias. State it.
- **m10. Two launch lines.** The docstring launch line (c3sel 21–22) is not the plan's (through `env_0900.sh cpu`). Both leave CUDA_VISIBLE_DEVICES empty (env_0900.sh: `cpu) CVD= ;;`, then `CUDA_VISIBLE_DEVICES=$CVD`), and the script refuses otherwise (lines 84–86). Register one of them.

## Answers to the brief's questions

**1. Fidelity to proposal v3.** The scripts follow it on:
- the documents (all val documents, the exact-copy test against the nine sources, at least 32 tokens, a fixed seed, 201 per domain, the first 1024 predicted tokens, UTF-8 bytes; proposal 21–25);
- our models (28612 criterion; avg_last4 and 22889 descriptive; c3pair line 32);
- the references (Pythia step143000 as criterion; step14000, DataDecide-300M and both open-sci-ref descriptive; c3pair 33–37);
- Chinese descriptive only (c3pair 121);
- the "same tokens" wording (line 33);
- the criterion (the gap, document-unit standard error with B fixed, 95% upper bound < 0, bootstrap of 2,000 with a fixed seed descriptive; c3pair 59–77 and 114–118);
- CPU only.

Deviations or additions: m5 (DataDecide path), I1 (the head test, if added) and I2 (the corpus description). The English half's anneal copy check (proposal 26) sits outside these scripts, in copy201_0830.

**2. Selection.**
- The prefilter on (length, first two tokens) cannot miss an exact copy, and blake2b-8 collisions are negligible.
- It scans every train shard of all nine sources and all val documents.
- Seeds 20261231 + k are fixed in the script.
- Decoded-text bytes and sha are recorded and re-checked by c3score (94–102).
- The 1024-token cut emphasises document heads (I1, m1).
- The distribution is a weak descriptor (I2, m3).

**3. References.**
- **EOS prefix:** the right document start for Pythia (eos = bos = 0, documents separated by `<|endoftext|>`) and for DataDecide (eos 50279, as in check_0140 55–64 and check_1415 134–147). For open-sci-ref it is plausible but unverified (eos = bos = 0).
- **2048 cut:** I3.
- **Tokenizers:** Pythia uses main/tokenizer.json (the GPT-NeoX-20B tokenizer); DataDecide uses the export's tokenizer.json; for open-sci-ref see m6.
- **Remote code:** `trust_remote_code` only for open-sci-ref (`auto_map` to `modeling_opensci`).
- **Loading:** `use_kernels=False` and fp32 (c3score 128).
- **Offline:** env_0900.sh sets `HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `env -i`, 3 OMP/MKL threads, and puts TMPDIR and HF_HOME on the data disk.

**4. English checks.** Ours: bit-identical is the right bar, since it is the same path and the same thread count. DataDecide: 0.05 nats per document is adequate. Neither covers Pythia (I4).

**5. The pair.**
- The standard errors (B fixed and ratio), the verdict ("advantage" only when the 95% upper bound with B fixed is below 0, otherwise "no advantage shown") and the zh section without a verdict follow the proposal. The report must use the proposal's honest wording (line 29, line 39).
- Missing criterion files are refused; missing descriptive files are listed as not scored.
- Missing: cut handling (I3) and file-identity checks (I5).

**6. Resources and safety.**
- **CPU and IO:** the selection is CPU and IO only (m7); scoring uses about 4.5 GiB per job for ours (check_0930), less for Pythia. At most two jobs at 3 threads beside two training runs at 8 threads each will oversubscribe the 8 cores. That lowers the ablations' throughput (a support number) but not their BPB; record the windows with `--cpu-jobs`.
- **Disk:** writes are small JSON files, well under the 1 GiB rule.
- **Process check:** the planned command lines (`env_0900.sh cpu …/envs/lm05b_eval/bin/python -I c3*.py`) contain none of the names abl_1231.sh line 53 matches. "lm05b_eval" does not contain "lm_eval".

**7. Register before scoring:**
- `c3sel_1230.json`'s hash: documents, hashes, copy rates and distribution, including the head-copy decision (I1);
- the rules for reference cuts (I3) and U+FFFD (m1);
- the c3score and c3pair hashes;
- the command lines;
- the identities of the criterion model and reference, with their hashes (I5);
- the passing English checks and Pythia checks (I4) before any criterion score;
- the corrected wording for the code half (I2) and the outcome wording (proposal 29, 39).

## Reads

All reads were made through `getn` with cache no-store. Times are +08, taken when each GET was issued. Every read returned HTTP 200.

| Time | Characters | Path (relative to /root) |
|---|---:|---|
| 12:29:41 | 1273 | autodl-tmp/lm05b_agents/cloze_0900/env_0900.sh |
| 12:29:41 | 5245 | autodl-tmp/data/tok/fineweb_edu/meta.json |
| 12:29:41 | 5540 | autodl-tmp/data/tok/zh_fineweb_edu/meta.json |
| 12:29:41 | 2994 | autodl-tmp/data/tok/code/meta.json |
| 12:29:41 | 3365 | autodl-tmp/data/tok/finemath/meta.json |
| 12:29:42 | 2898 | autodl-tmp/data/tok/wiki/meta.json |
| 12:29:42 | 1920 | autodl-tmp/data/tok/fineweb_edu_score4/meta.json |
| 12:29:42 | 14812 | autodl-tmp/data/tok/zh_fineweb_edu_score4/meta.json |
| 12:29:42 | 2900 | autodl-tmp/data/tok/code_anneal/meta.json |
| 12:29:42 | 1754 | autodl-tmp/data/tok/finemath4/meta.json |
| 12:30:39 | 570 | autodl-tmp/models/pythia-410m/step143000/config.json |
| 12:30:39 | 570 | autodl-tmp/models/pythia-410m/step14000/config.json |
| 12:30:39 | 396 | autodl-tmp/models/pythia-410m/main/tokenizer_config.json |
| 12:30:39 | 99 | autodl-tmp/models/pythia-410m/main/special_tokens_map.json |
| 12:30:39 | 730 | autodl-tmp/exports/dd300m_step45787/config.json |
| 12:30:39 | 505 | autodl-tmp/exports/dd300m_step45787/SOURCE.json |
| 12:30:39 | 1188 | autodl-tmp/models/refs/osr001-0.4b-dclm_iter8000/config.json |
| 12:30:40 | 156 | autodl-tmp/models/refs/osr001-0.4b-dclm_iter8000/tokenizer_config.json |
| 12:30:40 | 205 | autodl-tmp/models/refs/osr001-0.4b-dclm_iter8000/SOURCE.json |
| 12:30:40 | 1216 | autodl-tmp/models/refs/osr001-0.4b-nemotron-hq_iter8000/config.json |
| 12:30:40 | 156 | autodl-tmp/models/refs/osr001-0.4b-nemotron-hq_iter8000/tokenizer_config.json |
| 12:30:40 | 212 | autodl-tmp/models/refs/osr001-0.4b-nemotron-hq_iter8000/SOURCE.json |
| 12:30:40 | 11703 | autodl-tmp/lm05b_agents/check_1415_ddconv.py |

**Container reads, 12:25–12:28:** the brief, the three scripts, the proposal, check_1010_did201.py, check_0140_dd201.py and check_0930_score201.py.

**Not read:** the did201 JSON files, which were not needed.

## Addendum (about 12:55): re-review of the revised scripts by diff

**Scripts:**

| Script | New hash | Previous version |
|---|---|---|
| `c3sel_1230.py` | 49a74d7459741797 | `_v1` d2c5017843f75aef |
| `c3score_1230.py` | 5d93a7ddf0009026 | `_v1` bdd582ad53c454ec |
| `c3pair_1230.py` | 9b124aae8f3586f0 | `_v1` 78b08ff60a966588 |

No instance reads for this step.

**Container test (my own).** I ran a copy of the new `c3sel_1230.py` with BASE and TOKENIZER pointed at a fake tree in /tmp (nine sources, a small byte-level BPE tokenizer, rc 0):
- An exact copy planted in code_anneal: the code val document is excluded.
- A training document sharing the first 64 predicted tokens of a math val document, with a different tail, in finemath4: counted as a head copy only, and excluded.
- A 59-token shared prefix in zh_fineweb_edu_score4: passes the four-token prefilter but is not a head copy, as intended.
- A within-val duplicate in each domain: dropped once, and the two copies are never both drawn.
- Recorded: the pygments version, per-document U+FFFD counts and end flags, previews and the code-line share.

**Verdict: `c3sel_1230.py` (49a74d7459741797) can run now.** Blocking 0 and important 0 for the revised set. All five important findings are addressed:

- **I1 — head copies.** `head_keys_of` takes the first four predicted tokens, which exist since documents have at least 32 tokens. `head_hash` is blake2b-8 over the head length and the first min(64, L−1) predicted tokens. Head copies are excluded from the pool and counted per source. The new code is lines 92–103, 141–144, 160–161 and 182–195.
- **I2 — the code corpus.** The corpus is described as code-related web pages; previews, the code-line share and the lexer guess are recorded as hints.
- **I3 — windowed references.**
  - `ref_nll` scores every reference position exactly once. By hand: L = 2049 gives 2047 + 1 predictions, and L = 5000 gives 2047 + 1024 + 1024 + 904 = 4999 = L − 1, with at least 1024 tokens of context after the first window. The window input never exceeds 2047 tokens.
  - c3pair takes the criterion verdict on the documents without windows when any are windowed (the conservative choice), and prints windowed counts per pair.
- **I4 — `--check-hf`.** It compares the tokenizers ids with AutoTokenizer's on all 603 texts, compares the summed loss with `labels=` loss × n on 3 fitting documents per domain, and checks the config EOS against the tokenizer's EOS token.
- **I5 — the registry.** The selection hash, the c3score hash for every file, the criterion checkpoint with its model.pt hash, the Pythia folder, weights and tokenizer, and passing English and reference checks are all required. They are checked before anything is written (exit 2 otherwise).

Minor fixes also adopted: m1, m2, m3, m4, m7, m8 and m10. m5, m6 and m9 are to be handled as registration wording.

## Minor (revised scripts)

- **r1.** c3sel stores every head-candidate hash, i.e. every training document whose first four predicted tokens match a val head (line 161), not only the hashes that equal a val head. Common starts could make these sets large (millions of entries, hundreds of MB, minutes of Python). The per-source progress lines show the counts, so watch them. A cheap fix is to keep only hashes in the set of val head hashes.
- **r2.** `head_copies_by_source` also counts documents that have an exact copy (in my test, code_anneal: 1 for the exact copy). The head-only figure is `docs_with_head_copy_only`. Label it so in the registration.
- **r3. The tokenizer check is a hard stop.** It refuses unless `sha256(tokenizer.json)[:16]` equals every meta.json's `tokenizer_sha256_16` (76bd3004e0a09566). Check that equality once before launching. A mismatch would mean the token files may come from another tokenizer version, which must be resolved, not bypassed.
- **r4. The head test is stricter than the English half.** The English half's did201 selection used whole-document copies against stage 1 only. The pool now means "whole text and first 64 predicted tokens found nowhere in training", which can remove whole sites that share a boilerplate head; report the head-copy rate beside the result. Documents shorter than 65 tokens are matched only at equal length. Say both in the registration.
- **r5.** c3pair assumes the criterion reference's weights are `model.safetensors` (`files_sha16.get("model.safetensors")`). If the Pythia step folder holds `pytorch_model.bin`, a registry value of null would compare equal. Require a non-null weight hash and accept either file name.
- **r6.** The registry compares path strings as given (`ckpt`, `dir`, `tokenizer`; c3score records them unnormalised). Use realpath in both, or the pair will refuse on a trailing slash or a relative path. Failing that way is safe, only inconvenient.
- **r7.** Only the criterion reference must pass `--check-hf`. Running it for each descriptive reference (9 documents each) would catch tokenizer or EOS mismatches, for example open-sci-ref dclm's "GPT-NeoX-2" tokenizer.
- **r8.** In windowed reference scoring, a reference keeps at least 1024 of its own tokens of context. On zh that is less text than our model saw (up to 1024 of our tokens), so the zh descriptive gap leans slightly our way. Say so.
- **r9.** Documents whose text ends in U+FFFD are counted (c3pair records `replacement_char_docs`) but kept. Either state the small bias in our favour in the registration, or treat them like windowed documents for the criterion basis.
- **r10.** `DOLLAR_PAIR` still matches two money amounts on one line ("$5 and $10" gives "$5 and $"). This is descriptive only.
