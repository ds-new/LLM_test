# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sftfull_best | 171 | 0.466 | 0.468 | 0.152 | 0.988 | 15.404 | 0.906 | 0.971 | 0.668 | 0.560 | 0.003 | 0.029 | 0.006 | 5671 |

按证据位置 / L* 的准确率：

- sftfull_best: both 0.212 (n=80), table 0.578 (n=325), text 0.315 (n=108); L*=3 0.333 (n=3), L*=4 0.312 (n=109), L*=5 0.572 (n=348), L*=6 0.102 (n=49), L*=None 0.000 (n=4)

