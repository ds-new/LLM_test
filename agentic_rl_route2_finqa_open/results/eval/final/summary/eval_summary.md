# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k1

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 789 | 0.060 | 0.060 | 0.060 | 0.184 | 4.965 | 0.087 | 0.872 | 0.523 | 0.317 | 0.012 | 0.082 | 0.003 | 3317 |

按证据位置 / L* 的准确率：

- base: both 0.023 (n=131), table 0.076 (n=487), text 0.041 (n=171); L*=3 0.000 (n=6), L*=4 0.041 (n=169), L*=5 0.072 (n=531), L*=6 0.026 (n=76), L*=7 0.000 (n=1), L*=None 0.000 (n=6)

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 171 | 0.107 | 0.107 | 0.006 | 0.277 | 8.754 | -5.743 | 0.395 | 0.322 | 0.345 | 0.014 | 0.086 | 0.012 | 5729 |

按证据位置 / L* 的准确率：

- base: both 0.100 (n=80), table 0.117 (n=325), text 0.083 (n=108); L*=3 0.000 (n=3), L*=4 0.083 (n=109), L*=5 0.126 (n=348), L*=6 0.041 (n=49), L*=None 0.000 (n=4)

