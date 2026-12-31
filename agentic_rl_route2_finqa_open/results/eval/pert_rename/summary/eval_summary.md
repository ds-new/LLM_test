# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sft3ep | 171 | 0.567 | 0.567 | 0.251 | 1.000 | 15.152 | 0.655 | 0.973 | 0.701 | 0.610 | 0.004 | 0.001 | 0.000 | 4448 |
| sft6mix_rl | 171 | 0.634 | 0.634 | 0.316 | 0.986 | 16.158 | 1.661 | 0.978 | 0.783 | 0.708 | 0.021 | 0.001 | 0.012 | 5514 |

按证据位置 / L* 的准确率：

- sft3ep: both 0.338 (n=80), table 0.658 (n=325), text 0.463 (n=108); L*=3 0.333 (n=3), L*=4 0.468 (n=109), L*=5 0.649 (n=348), L*=6 0.265 (n=49), L*=None 0.000 (n=4)
- sft6mix_rl: both 0.463 (n=80), table 0.677 (n=325), text 0.630 (n=108); L*=3 0.333 (n=3), L*=4 0.633 (n=109), L*=5 0.681 (n=348), L*=6 0.367 (n=49), L*=None 0.000 (n=4)

