Reference 1.2139 BPB (mean of the 12-31 seeds at step 7630), seed gap 0.0011, threshold 0.0033; lower is better. Slopes 0.0775 (3000-6000) and 0.0698 (4500-6000) BPB per nat of tokens.

| run | step | mean | math | en_web | zh_web | code | wiki | last-3 mean | tokens/s | GFLOPs/token |
|---|---|---|---|---|---|---|---|---|---|---|
| t0102_moe | 7630 | 1.1892 | 1.1019 | 1.0623 | 1.2489 | 1.1599 | 1.3728 | 1.1937 | 143,692 | 0.502 |
| t0102_dense3 | 7630 | 1.1847 | 1.1026 | 1.0573 | 1.2435 | 1.1552 | 1.3651 | 1.1893 | 162,981 | 0.728 |
| t0102_base | 7630 | 1.2128 | 1.1259 | 1.0855 | 1.2729 | 1.1821 | 1.3974 | 1.2171 | 207,463 | 0.502 |
| t1231_a0_base_s1 | 7630 | 1.2134 | 1.1289 | 1.0834 | 1.2754 | 1.1804 | 1.3988 | 1.2179 | 204,664 | 0.502 |
| t1231_a0_base_s2 | 7630 | 1.2145 | 1.1265 | 1.0847 | 1.2770 | 1.1825 | 1.4018 | 1.2193 | 204,664 | 0.502 |

| | comparison | Δ mean | class | Δ last-3 | tokens/s ratio | FLOPs ratio | Δ time-adj. | Δ compute-adj. | Δ compute-adj. (4500-6000) | Δ math | Δ en_web | Δ zh_web | Δ code | Δ wiki |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1 | moe - base: the same active FLOPs and tokens (main) | -0.0236 | lower | -0.0234 | 0.693 | 1.000 | +0.0049 | -0.0236 | -0.0236 | -0.0240 | -0.0231 | -0.0240 | -0.0223 | -0.0246 |
| m2 | dense3 - base: moe's total parameters as a dense FFN, 1.45x FLOPs | -0.0280 | lower | -0.0278 | 0.786 | 1.451 | -0.0093 | +0.0008 | -0.0020 | -0.0233 | -0.0281 | -0.0294 | -0.0269 | -0.0323 |
| m3 | moe - dense3: the same total parameters | +0.0044 | higher | +0.0043 | 0.882 | 0.689 | +0.0142 | -0.0244 | -0.0216 | -0.0007 | +0.0050 | +0.0054 | +0.0047 | +0.0078 |
| q1 | moe - reference (12-31 seeds; support) | -0.0248 | lower | -0.0249 | 0.693 | 1.000 | +0.0037 | -0.0247 | -0.0247 | -0.0258 | -0.0217 | -0.0272 | -0.0216 | -0.0275 |
| q2 | dense3 - reference (12-31 seeds; support) | -0.0292 | lower | -0.0293 | 0.786 | 1.451 | -0.0105 | -0.0003 | -0.0032 | -0.0251 | -0.0268 | -0.0327 | -0.0263 | -0.0352 |

Routing at the last diagnostics pass (step 7000): training-time share per expert, max 0.129, min 0.121 over all MoE layers (healthy: max <= 0.250 and min >= 0.0625): True.

Rule (registered): active budget: candidate per FLOP at this scale, not per second with this implementation (m1 lower True, routing healthy True, m1 time-adjusted +0.0049); share of dense3's gain 0.84; total budget: the equal-compute estimate favours moe (m3 compute-adjusted -0.0244 and -0.0216 with the two slopes; the adjustments themselves -0.0288 and -0.0260, against a threshold of 0.0033).
- A candidate needs a second seed, and any main-line use a grouped-GEMM throughput measurement at the main shape and the user's decision on the parameter budget.
