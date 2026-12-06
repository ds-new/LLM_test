# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sft3c_best | 171 | 0.579 | 0.579 | 0.257 | 0.988 | 14.994 | 0.497 | 0.972 | 0.706 | 0.619 | 0.003 | 0.003 | 0.012 | 4425 |

按证据位置 / L* 的准确率：

- sft3c_best: both 0.350 (n=80), table 0.655 (n=325), text 0.519 (n=108); L*=3 0.333 (n=3), L*=4 0.523 (n=109), L*=5 0.658 (n=348), L*=6 0.204 (n=49), L*=None 0.000 (n=4)

