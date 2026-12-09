# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k1

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| len_best | 789 | 0.630 | 0.631 | 0.630 | 0.991 | 4.952 | 0.083 | 0.977 | 0.726 | 0.651 | 0.003 | 0.002 | 0.009 | 2200 |

按证据位置 / L* 的准确率：

- len_best: both 0.458 (n=131), table 0.727 (n=487), text 0.485 (n=171); L*=3 0.500 (n=6), L*=4 0.485 (n=169), L*=5 0.734 (n=531), L*=6 0.289 (n=76), L*=7 0.000 (n=1), L*=None 0.000 (n=6)

