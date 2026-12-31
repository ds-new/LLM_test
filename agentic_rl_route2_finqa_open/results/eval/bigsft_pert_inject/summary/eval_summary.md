# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigsft_best | 171 | 0.565 | 0.565 | 0.211 | 0.984 | 14.684 | 0.187 | 0.966 | 0.684 | 0.620 | 0.024 | 0.008 | 0.006 | 4604 |

按证据位置 / L* 的准确率：

- bigsft_best: both 0.350 (n=80), table 0.649 (n=325), text 0.472 (n=108); L*=3 0.333 (n=3), L*=4 0.477 (n=109), L*=5 0.652 (n=348), L*=6 0.204 (n=49), L*=None 0.000 (n=4)

