# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final | 171 | 0.632 | 0.634 | 0.327 | 0.992 | 16.240 | 1.743 | 0.973 | 0.790 | 0.709 | 0.015 | 0.002 | 0.006 | 5508 |

按证据位置 / L* 的准确率：

- final: both 0.438 (n=80), table 0.677 (n=325), text 0.639 (n=108); L*=3 0.333 (n=3), L*=4 0.642 (n=109), L*=5 0.678 (n=348), L*=6 0.347 (n=49), L*=None 0.000 (n=4)

