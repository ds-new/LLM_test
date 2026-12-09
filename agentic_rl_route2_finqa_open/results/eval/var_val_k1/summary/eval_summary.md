# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k1

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| var_best | 789 | 0.621 | 0.621 | 0.621 | 0.991 | 5.085 | 0.213 | 0.977 | 0.717 | 0.636 | 0.000 | 0.025 | 0.000 | 2240 |

按证据位置 / L* 的准确率：

- var_best: both 0.450 (n=131), table 0.713 (n=487), text 0.491 (n=171); L*=3 0.667 (n=6), L*=4 0.485 (n=169), L*=5 0.721 (n=531), L*=6 0.276 (n=76), L*=7 0.000 (n=1), L*=None 0.000 (n=6)

