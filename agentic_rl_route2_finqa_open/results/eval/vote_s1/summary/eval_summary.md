# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final | 171 | 0.663 | 0.663 | 0.339 | 0.996 | 16.515 | 2.018 | 0.973 | 0.795 | 0.712 | 0.023 | 0.002 | 0.000 | 5598 |

按证据位置 / L* 的准确率：

- final: both 0.512 (n=80), table 0.708 (n=325), text 0.639 (n=108); L*=3 0.333 (n=3), L*=4 0.651 (n=109), L*=5 0.716 (n=348), L*=6 0.388 (n=49), L*=None 0.000 (n=4)

