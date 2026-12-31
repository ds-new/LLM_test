# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k1

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigsft_best | 789 | 0.577 | 0.578 | 0.577 | 0.967 | 5.527 | 0.658 | 0.976 | 0.655 | 0.603 | 0.060 | 0.003 | 0.008 | 2370 |

按证据位置 / L* 的准确率：

- bigsft_best: both 0.443 (n=131), table 0.674 (n=487), text 0.404 (n=171); L*=3 0.333 (n=6), L*=4 0.408 (n=169), L*=5 0.682 (n=531), L*=6 0.289 (n=76), L*=7 0.000 (n=1), L*=None 0.000 (n=6)

