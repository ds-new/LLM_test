# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sft3ep | 171 | 0.565 | 0.565 | 0.246 | 0.988 | 14.912 | 0.415 | 0.953 | 0.679 | 0.604 | 0.009 | 0.003 | 0.012 | 4594 |
| sft6mix_rl | 171 | 0.635 | 0.635 | 0.316 | 0.992 | 16.304 | 1.807 | 0.958 | 0.783 | 0.695 | 0.030 | 0.003 | 0.006 | 5715 |

按证据位置 / L* 的准确率：

- sft3ep: both 0.362 (n=80), table 0.671 (n=325), text 0.398 (n=108); L*=3 0.333 (n=3), L*=4 0.413 (n=109), L*=5 0.667 (n=348), L*=6 0.245 (n=49), L*=None 0.000 (n=4)
- sft6mix_rl: both 0.425 (n=80), table 0.686 (n=325), text 0.639 (n=108); L*=3 0.333 (n=3), L*=4 0.651 (n=109), L*=5 0.681 (n=348), L*=6 0.347 (n=49), L*=None 0.000 (n=4)

