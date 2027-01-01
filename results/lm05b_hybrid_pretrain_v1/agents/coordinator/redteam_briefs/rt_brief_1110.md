# Red-team brief, 2026-12-31 11:10: tiny ablations of the plan's table

You are the project's standing red team (lm05b: a 0.5B hybrid Gated DeltaNet + gated attention model pretrained on
an AutoDL 2×A800 instance). The user asked at 10:35 to add the plan's ablation experiments. Before any GPU time,
review the wrapper, the run list and the registration text below, and find what could make the runs harmful,
wrong or uninterpretable. Be adversarial and concrete: cite file and line for each finding.

## Rules for you (binding)

- Read the instance only by GET, through the browser helper `getn(path, format)` (Jupyter contents API, cache
  no-store; paths are relative to /root, e.g. `autodl-tmp/lm05b/scripts/ablations.sh`). Record the time of each read.
- No writes on the instance, no terminal, never call `sh2` or `put`, and never overwrite the page globals `JT`,
  `getn`, `sh2`, `put`. Any global you create must start with `rt1110_`.
- Use the browser tool `mcp__remote-devices__Claude_Browser__browser_repl` (load it with ToolSearch first). One call
  must finish within 45 s.
- You may read and write files in this container. Write your record to `/home/claude/sync/s1100/rt_check_1110.md`.
- Never put the instance's URL or host name in your record.

## What to review (container files)

- `/home/claude/sync/s1100/abl_1231.sh` (sha16 b7c2fa1c51039112): one worker per GPU, runs its lines of the spec file.
- `/home/claude/sync/s1100/specs_1231.txt` (df83bb061190fe7e): the eight runs.
- `/home/claude/sync/s1100/check_abl_1231.py` (9c7915992fe605a6): CPU check of the specs; its output on the
  instance is `autodl-tmp/lm05b_agents/abl_1231/records/check_abl_1231.json` (passed at 10:48).
- `/home/claude/sync/s1100/dec_1110_draft.md`: the decision entry to be registered before any run.

The same three files are on the instance in `autodl-tmp/lm05b_agents/abl_1231/` with the same hashes.

## Instance files to compare against (read-only)

- `autodl-tmp/lm05b/scripts/ablations.sh`, `scripts/ablations_parallel.sh`, `scripts/run_train.sh`,
  `scripts/pack_wandb_offline.sh`: the 12-25 queue that ran ten tiny runs; the wrapper must launch the same way.
- `autodl-tmp/lm05b/configs/train/tiny.yaml`, `configs/model/tiny_hybrid.yaml`, `configs/data/ablation_mix.yaml`.
- `autodl-tmp/lm05b/lm05b/config.py`, `lm05b/train.py`, `lm05b/model/layers.py`, `lm05b/model/model.py`,
  `lm05b/tools/summarize_runs.py`.
- `autodl-tmp/runs/tiny_a0_base_s1/config.json`: the config the 12-25 base seed actually ran with. Compare it with
  what the current code would produce for t1231_a0_base_s1 (new fields since 12-25 and their defaults); any new
  default that changes tiny training is a finding.
- `autodl-tmp/lm05b_agents/AGENTS.md` and `autodl-tmp/lm05b_agents/decisions.md` (search for "G1"): the rule.
- `autodl-tmp/lm05b_agents/cloze_0900/run_cloze_0900.sh`: the cloze runner, which refuses while a training process
  runs; the ablations are scheduled after the cloze work for that reason.

## The plan's ablation table (the user's request)

| ID | override | question | priority | adoption |
|---|---|---|---|---|
| a4_value_residual | value_residual=true | is first-layer V residual worth losing exportability | P1 | gain > 2σ and accept own inference code |
| a5_peri_ln | peri_ln=true | re-normalise sublayer outputs | P1 | same |
| a6_xsa | xsa=true | projection excluding own V | P2 | same |
| a7_relu2 | mlp_type=relu2 | is ReLU² better than SwiGLU | P2 | same |
| a8_zloss | z_loss=1e-5 | is output z-loss needed | P2 | turn on if no loss and log-Z steadier |

The registered G1 rule (12-25 18:10) replaced "2σ" with max(3 × seed gap, 0.003) at the final step.

## Questions

1. Safety: can the wrapper shut down the instance, delete or overwrite anything outside its own new run
   directories, collide with a cloze run on the same GPU, or leave the GPU or disk in a bad state?
2. Fidelity: will each run use exactly the 12-25 tiny setup plus its one override? Check the argument handling
   (`--set`, `--model_set`, word splitting), the seeds (base seeds 1 and 2; variants use the yaml's 1234 as on
   12-25), and the run names.
3. Validity: is the comparison sound (fresh seed pair as reference, G1, one seed per variant)? Is the d_ff 2304
   choice for ReLU² right, and is adding z-loss 1e-4 reasonable? Is anything needed to read the results that the
   runs will not record (log-Z, throughput, per-domain BPB)?
4. Resources: disk (about 4.3 GiB free now; the cloze work frees and uses space), CPU (8 cores), time.
5. The registration text: anything inaccurate, missing or not fixed before results?

Classify each finding as blocking (must fix before any run), important (fix before results are read) or minor.
End the record with the list of reads and their times.
