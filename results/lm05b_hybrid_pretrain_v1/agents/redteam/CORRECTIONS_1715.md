# Corrections to earlier red-team records (from rt_check_1715.md, item 4, w3)

These records are kept unchanged, since their sha256 values are logged in decisions.md. Read them with these corrections.

- rt_check_1110.md, line 135 (M4): it recommended the per-project archive of lm05b_agents/wandb_pack_loop.sh, synced with `wandb sync --project lm05b-ablations`, without checking the loop's folder patterns. The loop packs only `tiny_*` and `proxy_*` for that project, so the 12-31 runs (`t1231_*`) were never in it. They are in a separate archive, lm05b-ablations-1231_wandb.tar.gz (3,467,228 B, sha256 73fca11545712e19, made 2026-12-31 17:01:49).
- rt_check_1530.md, line 272: "Each run packs its own offline wandb logs when it ends" is wrong. scripts/pack_wandb_offline.sh, which runs at the end of every training run, writes a cumulative archive of every project under runs/ (rt_check_1110.md lines 101 and 134 had this right). Its conclusion still held: a pack made before about 16:45 held round 4 only in part. The 15:50 note in decisions.md copied the wrong wording.
