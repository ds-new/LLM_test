# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k1

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigrobv_best | 789 | 0.420 | 0.421 | 0.420 | 0.763 | 7.266 | 2.379 | 0.973 | 0.469 | 0.543 | 0.305 | 0.010 | 0.042 | 2657 |

按证据位置 / L* 的准确率：

- bigrobv_best: both 0.298 (n=131), table 0.474 (n=487), text 0.357 (n=171); L*=3 0.500 (n=6), L*=4 0.349 (n=169), L*=5 0.480 (n=531), L*=6 0.184 (n=76), L*=7 0.000 (n=1), L*=None 0.000 (n=6)

