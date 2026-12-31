# FinQA-Open 评测汇总

准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。

## val_k3

| 模型 | n | acc_q | acc_q_rounded | acc_session_all | submitted_q | calls | excess | first_search_hit | phi_final | full_info_at_submit | dup_rate | invalid_rate | truncated | tokens_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sft3ep | 171 | 0.454 | 0.456 | 0.158 | 0.982 | 16.292 | 1.795 | 0.972 | 0.567 | 0.490 | 0.039 | 0.002 | 0.018 | 4559 |
| sft6mix_rl | 171 | 0.596 | 0.596 | 0.269 | 0.971 | 17.772 | 3.275 | 0.958 | 0.740 | 0.669 | 0.042 | 0.001 | 0.023 | 6183 |

按证据位置 / L* 的准确率：

- sft3ep: both 0.300 (n=80), table 0.529 (n=325), text 0.343 (n=108); L*=3 0.333 (n=3), L*=4 0.349 (n=109), L*=5 0.529 (n=348), L*=6 0.204 (n=49), L*=None 0.000 (n=4)
- sft6mix_rl: both 0.375 (n=80), table 0.649 (n=325), text 0.602 (n=108); L*=3 0.333 (n=3), L*=4 0.606 (n=109), L*=5 0.644 (n=348), L*=6 0.306 (n=49), L*=None 0.000 (n=4)

