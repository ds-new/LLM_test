# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| staleraw_best | 171 | 0.522 | 0.522 | 0.158 | 0.967 | 17.018 | 2.520 | 0.961 | 0.648 | 0.554 | 0.065 | 0.000 | 0.000 | 6275 |

按证据位置 / L* 的准确率：

- staleraw_best: both 0.350 (n=80), table 0.532 (n=325), text 0.620 (n=108); L*=3 0.333 (n=3), L*=4 0.624 (n=109), L*=5 0.540 (n=348), L*=6 0.224 (n=49), L*=None 0.000 (n=4)

