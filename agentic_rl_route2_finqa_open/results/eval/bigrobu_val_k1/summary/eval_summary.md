# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k1

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigrobu_best | 789 | 0.548 | 0.548 | 0.548 | 0.984 | 5.226 | 0.354 | 0.970 | 0.627 | 0.566 | 0.022 | 0.002 | 0.015 | 2588 |

按证据位置 / L* 的准确率：

- bigrobu_best: both 0.405 (n=131), table 0.628 (n=487), text 0.427 (n=171); L*=3 0.167 (n=6), L*=4 0.438 (n=169), L*=5 0.637 (n=531), L*=6 0.250 (n=76), L*=7 0.000 (n=1), L*=None 0.000 (n=6)

