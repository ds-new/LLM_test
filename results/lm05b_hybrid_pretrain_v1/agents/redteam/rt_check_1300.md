# rt_check_1300: registry, lanes, 12:55 entry, selection, check results and ablation watch

**Reviewer:** standing red team, independent subagent. Written 2026-12-31, about 13:05 +08.

**Method:**
- **Instance reads.** 35 GETs through `getn`, cache no-store, 12:57:51–13:02:29 +08, listed at the end. 31 returned HTTP 200; the four 404s were switch captures not yet written.
- **Rules kept.** No writes, no terminal, no `sh2` or `put`, and `JT`/`getn`/`sh2`/`put` untouched. New REPL names start with `rt1300_`. Hashes were computed in the REPL from base64 reads.
- **A session interruption** about 13:00–13:02 lost no REPL state.

**Result: blocking 0, important 0, minor 7.** Nothing needs to stop. The registry will satisfy `check_registry`. The lanes are as registered. All three gate checks passed. The ablations show no stop, no error and no throughput drop.

## 1. Registry: c3reg_1230.json against check_registry and the 12:55 entry

**Hashes on the instance (computed from the GETs):**

| File | sha16 | Size |
|---|---|---|
| `c3reg_1230.json` | 57aa99fff7631183 | 1,686 B, identical to the container copy |
| `c3pair_1230.py` | 9b124aae8f3586f0 | |
| `c3score_1230.py` | 5d93a7ddf0009026 | |
| `c3sel_1230.py` | 49a74d7459741797 | |
| `c3sel_1230.json` | c57632a0419dced7 | 401,425 B |
| `lanes_1257.txt` | ba016d73d905f9f0 | |
| `decisions.md` | 62035c8312e30c71 | 399,075 B, 222 lines; three "12:55" entries |

**Fields `check_registry` reads, all present with the exact path strings the lanes pass:**

| Field | Value |
|---|---|
| `c3sel_sha16` | c57632a0419dced7 |
| `c3score_sha16` | 5d93a7ddf0009026 |
| `criterion.ours.ckpt` | `/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612` |
| `criterion.ours.model_pt_sha16` | 6b0747da39c6691c |
| `criterion.ref.dir` | `/root/autodl-tmp/models/pythia-410m/step143000` |
| `criterion.ref.model_safetensors_sha16` | 1c88b0bf18293fae |
| `criterion.ref.tokenizer` | `/root/autodl-tmp/models/pythia-410m/main/tokenizer.json` |
| `criterion.ref.tokenizer_sha16` | c24618a1b3e6a381 |
| `english_checks` | `c3eng32_step28612.json`, `c3eng32_datadecide-fwedu-300m_step45787.json` |
| `ref_check` | `c3check_pythia143000.json` |

**Against `reg_hashes_1250.txt`:** model.pt 6b0747da…, step143000 model.safetensors 1c88b0bf…, step14000 06d9b49c… and the main tokenizer c24618a1… all equal. Our tokenizer.json is 76bd3004e0a09566, which equals every meta.json's `tokenizer_sha256_16` (r3 confirmed).

**Agreement with c3score's own records.** These files record the same values c3score computed itself, so `check_registry` will pass on them:
- `c3eng32_step28612.json`: ckpt string identical, `model_pt_sha16` 6b0747da39c6691c, script 5d93a7ddf0009026.
- `c3check_pythia143000.json` and `c3_code_pythia143000.json`: dir string identical, model.safetensors 1c88b0bf18293fae, tokenizer path identical, sha c24618a1b3e6a381, script 5d93a7ddf0009026, selection c57632a0419dced7.

**File names.** The English-check and reference-check names follow c3score's naming: `c3eng32_<NAME>` and `c3check_<NAME>`, with NAME step28612, datadecide-fwedu-300m_step45787 and pythia143000.

**Saved comparison files:**
- `did201_0830_step28612.json` is f756865894bf15e0. The English check records the same value as `against_sha16`.
- `dd201_0140_datadecide-fwedu-300m_step45787.json` is dd21911984199026, check_0930's registered value.
- Both hashes appear in decisions.md.

## 2. Lanes: lanes_1257.txt

- **Names** match c3pair's OURS list (step28612, avg_last4, s1_22889) and REFS list (pythia143000, pythia14000, dd300, osr_dclm8000, osr_nemo8000). The DataDecide English check uses the name of its saved file, datadecide-fwedu-300m_step45787; its scoring uses dd300.
- **Order:**
  - The criterion pair comes first: lane A runs the English check of ours, then code and math for step28612; lane B runs `--check-hf` for pythia143000, then the DD English check, then code and math for pythia143000.
  - Each descriptive reference runs after its own `--check-hf` (pythia14000, dd300, osr_dclm8000, osr_nemo8000).
  - Each lane is one `&&` chain, so a failed check stops everything after it.
- **Flags:** `--trust-remote-code` appears 8 times, exactly on the 8 open-sci-ref commands. Both Pythia steps use `/root/autodl-tmp/models/pythia-410m/main/tokenizer.json`.
- **Process check:** no lane string matches abl_1231.sh's pattern (lm_eval, run_cloze_0900, verify_export_0900, export_floor_0900, eval_model); tested with the same regex. This matters because each `bash -c` holds its whole chain in its command line. "cloze_0900/env_0900.sh" and "lm05b_eval" do not match.

## 3. dec_1255_add.md against c3sel_1230.json and c3sel_1230.log

**Supported by the files:**
- **Run and output:** 12:49:09–12:49:41 by the 32.2 s runtime, peak RSS 0.94 GiB, script 49a74d7459741797, output c57632a0419dced7.
- **Val files and scan:**
  - each val file has 5,000 documents of at least 32 tokens, with the stated val sha16s and token counts;
  - 133 train shards (32+22+13+18+12+9+9+10+8), 20,554,618,448 tokens;
  - head candidates per source 4,230–340,880.
- **Copies and draw:**
  - exact copies: code 6 (fineweb_edu 6, fineweb_edu_score4 1), zh 0, math 0;
  - head-only copies: code 98 (1.96%), zh 108 (2.16%: zh 106, zh_score4 4), math 214 (4.28%: finemath 213, finemath4 118, fineweb_edu 2, code 2, wiki 1);
  - no repeats within val;
  - clean counts 4,896, 4,892 and 4,786;
  - seeds 20261231, 20261232 and 20261233.
- **Scored text:**

  | Domain | Tokens | Bytes | Median tokens per doc | Docs at the 1,024 cap | Bytes per token |
  |---|---|---|---|---|---|
  | code | 73,659 | 318,054 | 271 | 18 | 4.32 |
  | zh | 144,646 | 741,670 | 773 | 70 | 5.13 |
  | math | 149,768 | 533,378 | 854 | 85 | 3.56 |

- **Descriptive:** code-line share median 0.188 with 20 documents over half; pygments 2.19.2; zh CJK median 0.8525, 199 over half; math 42 documents with LaTeX commands and 55 with $…$ pairs; 0 U+FFFD among the selected documents.
- **Registry:** the details match.
- **Round 1:** ended 12:27:10 and 12:28:33, rc 0 (worker logs). Round 2 started at those times with free disk of 9,415,094,272 B and 10,100,224,000 B. The reference arithmetic holds: (1.213390 + 1.214498)/2 = 1.213944, gap 0.001108, threshold 0.003324.
- **Correction:** the 133-shard correction to my rt_check_1235 m7 is right; "82" was my error.

**Not supported by the files I read (n5):**
- the 1,621,370,224 B size of the Pythia safetensors;
- the upload details (tgz sha and offsets 2577/2572);
- `sum_c3sel_1250.py`'s hash;
- the six-decimal round-1 BPB values (consistent with the arithmetic, but I did not re-read the fresh metrics.jsonl).

## 4. Sanity check of c3sel_1230.json

- **Checked per domain:**
  - 201 documents, sorted by index (all below 5,000), with 201 distinct document hashes;
  - each row consistent: `tokens_scored` = min(doc_tokens, 1025) − 1, and end − start = doc_tokens;
  - the seeds as stated;
  - 0 repeated 50-character preview starts in code and zh, and 1 in math.
- **What cannot be checked from the file (n1).** The JSON holds only counts of exact, head and within-val exclusions, not their indices. Whether the 201 are clean, and that they were drawn by `default_rng(seed).choice(clean)`, can therefore not be re-verified from the registered file alone; it rests on the reviewed code.
- **Bias for the criterion: nothing beyond what the 12:55 entry states.** For code and math, the references need no windows: c3_code_pythia143000 has 0 windowed documents and at most 1,070 tokens. Head copies excluded: code 98, math 214, a conservative direction.
- **What "code" means here (n2).**
  - The median code-line share is 0.188. Samples of the previews include:
    - a physicians' page;
    - an economist's research statement;
    - a Hungarian seminar notice;
    - several forum questions.
  - 25 of 201 previews contain non-ASCII text.
  - So the code criterion is mostly measured on prose web pages from our own code-recall source, an in-distribution, partly non-English set.
  - The verdict wording must carry this. As a descriptive aside, show the 20 documents with more than half code lines.
- **Math.** It includes programming and forum pages (a Chinese competitive-programming blog with C++, SQL Q&A, the Python statistics docs). One preview begins with U+FEFF (n7): 3 bytes, the same for every model, so harmless.

## 5. Gate checks and lanes

- **`c3eng32_step28612.json`: PASS.** Bit-identical: max |diff| 0.000e+00 nats against did201_0830_step28612.json (f756865894bf15e0). 32 documents, 83,082 bytes, scored in 129 s, peak RSS 4.58 GiB.
- **`c3eng32_datadecide-fwedu-300m_step45787.json`: PASS.** Max |diff| 0.000e+00 nats, bit-identical against dd201_0140 (dd21911984199026), well inside 0.05. `LlamaForCausalLM`, eos 50279, 0 windowed.
- **`c3check_pythia143000.json`: PASS on all three checks:**
  - tokenizer ids equal on 603 of 603 texts;
  - loss alignment max |diff| 2.53e-4 nats on 9 documents, against a tolerance of ≥ 0.05;
  - EOS 0 = '<|endoftext|>'.
- **Lane progress at 13:02:**
  - Lane B: `c3_code_pythia143000.json` written 13:00:09, with integrity fields matching the registry; math pythia143000 was at 75/201.
  - Lane A: code step28612 was at 50/201.
  - Neither log has an `rc=` line; no lane has stopped.

## 6. Ablations (read-only)

- **Runs:**

  | GPU | Run | Started | Free disk at start | Step at 13:02 | tok/s |
  |---|---|---|---|---|---|
  | 0 | a4_value_residual | 12:27:10 | 9,415,094,272 B | 3120 | 203.3k |
  | 1 | a5_peri_ln | 12:28:33 | 10,100,224,000 B | 2990 | 201.7k |

  No Traceback, error or nonzero rc lines in either worker log.
- **Throughput.** Medians of tok/s records, excluding every hundredth window's dip:

  | GPU | Before the CPU lanes | During the lanes |
  |---|---|---|
  | 0 | 204.9k (steps 1000–2400) | 204.1k (from step 2650), −0.4% |
  | 1 | 202.6k | 202.5k, −0.05% |

  This is well inside 3%. a5 runs about 1% below a4 throughout, which is Peri-LN's extra norms, not the CPU lanes. The round-2 end estimate of about 13:52 / 13:53–13:54 stands.
- **Poller captures:**
  - a4: steps 1000 (12:38:46), 2000 (12:49:46) and 3000 (13:00:56);
  - a5: steps 1000 (12:40:06) and 2000 (12:51:26), with step 3000 due about 13:02:30.
- **Captured values, descriptive only.** a4's value-residual weight on the first attention layer's V, sigmoid(vr_logit), went from 0.785 at step 1000 to 0.854 at step 2000. a5's mean post-norm gains range 0.72–1.76, with the largest at blocks.7.post_mixer_norm.

## Minor

- **n1.** c3sel_1230.json does not list the excluded document indices (exact, head, within-val), so the cleanliness and the draw of the 201 cannot be re-verified from the registered file alone. In a future version, record them, or keep a read-only check script.
- **n2.** The "code" set is mostly prose pages: median code-line share 0.188, only 20 of 201 documents over half, some pages off-topic or not in English. State this beside the code verdict and show the 20-document subset descriptively.
- **n3.** For code, the entry lists head copies only as "all 98 in the code source". The log also shows fineweb_edu 11 and fineweb_edu_score4 2, which include the exact copies (r2). List them, as the entry does for zh and math.
- **n4.** "No document contains U+FFFD" should read "no selected document": the count is computed only for the 603 selected documents.
- **n5.** The four statements named at the end of section 3 are not supported by the files read here.
- **n6.** c3pair enforces only the criterion reference's `--check-hf`. The descriptive references' checks are enforced only by the `&&` order of the lanes. If a descriptive score is ever re-run outside a lane, c3pair would accept it unchecked. Consider adding their `c3check_*` files to the registry's checked set.
- **n7.** One selected math text begins with U+FEFF (BOM). This is harmless.

## Process note: per-piece sha256 for uploads

Yes. In future base64 uploads I would require:
- a sha256 for each piece (for example, each ≤ 64 KB chunk), checked on arrival and before decoding;
- a piece that does not match is sent again whole, never patched by hand. The in-place fix at offset 2577 needed a second fix at 2572;
- after that, the whole payload's sha256, the decoded archive's sha256 before extraction, and each extracted file's sha256 against the container copy. That last step was done this time and found the three scripts identical.

## Reads

All reads were made through `getn` with cache no-store. Times are +08, taken when each GET was issued. Paths are relative to `/root/autodl-tmp/lm05b_agents/`.

| Time | Format | Status | Characters | Path |
|---|---|---|---:|---|
| 12:57:51 | base64 | 200 | 2278 | c3_1230/c3reg_1230.json |
| 12:57:51 | base64 | 200 | 17269 | c3_1230/c3pair_1230.py |
| 12:57:51 | base64 | 200 | 22878 | c3_1230/c3score_1230.py |
| 12:57:52 | base64 | 200 | 19534 | c3_1230/c3sel_1230.py |
| 12:57:52 | base64 | 200 | 12637 | c3_1230/lanes_1257.txt |
| 12:57:52 | base64 | 200 | 542279 | c3_1230/c3sel_1230.json |
| 12:57:52 | base64 | 200 | 539102 | decisions.md |
| 12:57:52 | text | 200 | 621 | c3_1230/reg_hashes_1250.txt |
| 12:57:52 | text | 200 | 2662 | c3_1230/c3sel_1230.log |
| 12:57:53 | text | 200 | 159 | c3_1230/laneA_1257.log |
| 12:57:53 | text | 200 | 1268 | c3_1230/laneB_1257.log |
| 12:58:44 | text | 200 | 2170 | c3_1230/c3check_pythia143000.json |
| 12:58:44 | text | 200 | 5066 | c3_1230/c3eng32_datadecide-fwedu-300m_step45787.json |
| 12:58:45 | text | 200 | 4087 | c3_1230/c3eng32_step28612.json |
| 12:58:45 | text | 200 | 342305 | c3_1230/c3sel_1230.json |
| 12:58:45 | text | 200 | 601 | c3_1230/laneA_1257.log |
| 12:58:45 | base64 | 200 | 32365 | did201_0830_step28612.json |
| 12:58:45 | base64 | 200 | 43173 | dd201_0140_datadecide-fwedu-300m_step45787.json |
| 12:59:51 | text | 200 | 86011 | abl_1231/records/worker_gpu0.log |
| 12:59:52 | text | 200 | 84936 | abl_1231/records/worker_gpu1.log |
| 12:59:52 | text | 200 | 898 | abl_1231/records/watch_switch_1231.log |
| 12:59:52 | text | 200 | 682 | abl_1231/records/switch_t1231_a4_value_residual_step00001000.json |
| 12:59:52 | text | 200 | 678 | abl_1231/records/switch_t1231_a4_value_residual_step00002000.json |
| 12:59:52 | text | 404 | 12 | abl_1231/records/switch_t1231_a4_value_residual_step00003000.json |
| 12:59:52 | text | 404 | 12 | abl_1231/records/switch_t1231_a4_value_residual_step00004000.json |
| 12:59:52 | text | 200 | 135583 | abl_1231/records/switch_t1231_a5_peri_ln_step00001000.json |
| 12:59:53 | text | 200 | 135284 | abl_1231/records/switch_t1231_a5_peri_ln_step00002000.json |
| 12:59:53 | text | 404 | 12 | abl_1231/records/switch_t1231_a5_peri_ln_step00003000.json |
| 12:59:53 | text | 404 | 12 | abl_1231/records/switch_t1231_a5_peri_ln_step00004000.json |
| 13:02:17 | text | 200 | 651 | c3_1230/laneA_1257.log |
| 13:02:17 | text | 200 | 1962 | c3_1230/laneB_1257.log |
| 13:02:17 | text | 200 | 87801 | abl_1231/records/worker_gpu0.log |
| 13:02:18 | text | 200 | 86498 | abl_1231/records/worker_gpu1.log |
| 13:02:18 | text | 200 | 1018 | abl_1231/records/watch_switch_1231.log |
| 13:02:29 | text | 200 | 24435 | c3_1230/c3_code_pythia143000.json |

**Container reads, 12:57–13:02:** `c3reg_1230.json` and `dec_1255_add.md` in /home/claude/sync/s1250, and the s1230 scripts.

**Note on the terminal preview:** the browser tool's automatic preview showed the terminal throughout. This was not a getn read, and nothing in this record rests on it.

## Addendum (about 13:15): c3sub_1310.py (4000431df060e7ce), container review

**Method.** I read the script, diffed its input checks against c3pair_1230.py's `load` and `check_registry`, and ran my own copy in /tmp/rt1300_sub on a copy of the decision agent's fake tree (/tmp/c3sub). No instance access.

**Result: blocking 0, important 0, minor 5.** The script is fit to run after c3pair as planned.

**Works as described:**
- **Normal run:** rc 0, and the three splits partition the documents (134 + 67 = 201 in the fake tree; 20 + 181 on the real selection).
- **Independent check:** my own gap and se on each split equal the script's (largest difference 5.6e-17). `all` equals `compare()` on all rows, and the `j` list is right.
- **Refusals, each exit 2 with nothing written:**
  - c3pair changed by one byte;
  - a row's bytes changed;
  - a score file with another script hash;
  - an existing output.
- **No bytecode:** no `__pycache__` is written, since `sys.dont_write_bytecode` is set before the import.
- **No verdict:** none is printed, and the output's `what` field says descriptive only.

## Minor (c3sub_1310.py)

- **s1. Modules in the script's folder can shadow the ones c3pair imports.** `sys.path.insert(0, HERE)` (line 38) happens before c3pair's own imports, so a `statistics.py` or `numpy.py` lying in c3_1230 would be imported and run. I demonstrated both:
  - a stray `statistics.py` gave a crash with rc 1;
  - a `numpy.py` that exits made the script return rc 0 with no output written;
  - `math` is a builtin module and was not shadowed.

  c3_1230 holds no such files now. Fix: load c3pair with `importlib.util.spec_from_file_location` from its path, without touching `sys.path`, and hash the exact bytes that are executed. That also closes the small gap between the hash check (line 35) and the import (line 39).
- **s2. The gate checks are not enforced.** The script "applies c3pair's input checks" but not `check_registry`'s English-check and reference-check conditions, and it does not require c3pair_1230.json to exist. It ran and wrote output in a tree that has neither the gate-check files nor c3pair's output (rc 0). Fix: require c3pair_1230.json with the same `registry_sha16` and `c3sel_sha16`, or call c3pair's `check_registry` on the two code files.
- **s3. Unexpected errors exit 1 with a traceback**, for example a shadowed module, or a split with fewer than 2 documents (`statistics.stdev` raises). The docstring lists only 0 and 2. Either refuse with 2 when a split has fewer than 2 documents and document exit 1, or catch the error as c3score does.
- **s4.** The registry's own hash is only recorded, not checked against the registered value (57aa99fff7631183), as in c3pair.
- **s5. The 20-document subset is descriptive only, and depends on registration timing.** It was registered in the 13:10 entry. If c3_code_step28612.json, or any code bits/byte of step28612, had been read before that entry was written, say so beside the subset numbers.

**Check of the 13:10 entry (dec_1310_add.md, ac0ffb7a131a3c84).** It states rt_check_1300 correctly: counts, all checks passed, lane facts, throughput, n1–n7 and the upload rule. The precise round-1 values (1.2133895007 and 1.2144976448) round to the 12:55 entry's figures.

## Addendum (about 13:16): c3sub_1310.py v2 (982542404b4dc3af) against v1 (4000431df060e7ce)

**Diff.** The diff touches only:
- the docstring and exit codes;
- c3pair is now loaded by `exec` of the hashed bytes into a fresh `types.ModuleType`, with no `sys.path` change and no import;
- the registry's own hash is checked against `REGISTRY_SHA16` 57aa99fff7631183;
- c3pair_1230.json is required, with matching `registry_sha16` and `c3sel_sha16`;
- each split must have at least 2 documents;
- exit 1 with a traceback for unexpected errors;
- a recorded `c3pair_json_sha16`.

The splits, `compare()` calls, input checks and output fields are otherwise unchanged.

**My runs.** I used /tmp/rt1300_sub2: the fake tree with `REGISTRY_SHA16` replaced by the fake registry's hash, plus a hand-made c3pair_1230.json.
- **Normal run:** rc 0, and every gap, se, upper bound, bootstrap interval, n and byte total equals v1's output on the same data.
- **Shadow modules:** a `numpy.py` and a `statistics.py` in the folder now have no effect (rc 0, output written, neither ran).
- **Refusals (exit 2, nothing written):**
  - c3pair_1230.json missing;
  - c3pair_1230.json naming another selection;
  - the registry changed by one byte.
- **Corrupt score file:** exit 1 with a traceback, nothing written.
- **Bytecode:** no `__pycache__`.

s1–s4 are resolved.

**s5, from the decision agent's facts.** The n2 subset was appended on the instance at 13:06:41. At that moment c3_code_step28612.json did not exist; lane A was at 175/201 at 13:08:27. The only code score seen was Pythia's overall 1.007995 bits/byte, which is also in this record's section 5. A reference-only figure does not show the comparison, so the subset was fixed before any of our code, math or zh scores existed. It is not an adaptive choice.

**Result for v2: blocking 0, important 0, minor 1.**

- **t1.** c3pair_1230.json's own `script_sha16` is not checked. A c3pair_1230.json with the right two hashes but `script_sha16` 0000000000000000 was accepted (rc 0). Requiring it to equal `reg["c3pair_sha16"]` would tie the gate to an output of the registered c3pair, which writes the JSON only after `check_registry` has passed. It is optional, since the real file is written by c3pair itself.

## Addendum (about 13:17): c3sub_1310.py v3 (493d1f75225d293c) against v2 (982542404b4dc3af)

- **Diff:** only the docstring sentence and the condition on c3pair_1230.json changed. Its `script_sha16` must now also equal `reg["c3pair_sha16"]`.
- **My runs** (/tmp/rt1300_sub3, fake tree):

  | c3pair_1230.json | Result |
  |---|---|
  | wrong `script_sha16` | refused, exit 2, nothing written |
  | without `script_sha16` | refused, exit 2, nothing written |
  | registered 9b124aae8f3586f0 | rc 0, output written; all three splits equal v1's output on the same data |

- **Status:** t1 is resolved. **v3: blocking 0, important 0, minor 0.**
