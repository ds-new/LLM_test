Reference 1.2139 BPB (mean of the 12-31 seeds at step 7630), seed gap 0.0011, threshold 0.0033; lower is better. Stable-phase slope 0.0775 BPB per nat of tokens (steps 3000-6000).

| run | step | mean | math | en_web | zh_web | code | wiki | last-3 mean | tokens/s | log Z |
|---|---|---|---|---|---|---|---|---|---|---|
| t0102_gdn2 | 7630 | 1.2073 | 1.1186 | 1.0812 | 1.2679 | 1.1781 | 1.3907 | 1.2115 | 148,058 | 14.902 |
| t0102_gdn_wide | 7630 | 1.2067 | 1.1211 | 1.0779 | 1.2676 | 1.1749 | 1.3920 | 1.2113 | 194,888 | 14.658 |
| t0102_kda | 7630 | 1.2074 | 1.1173 | 1.0819 | 1.2682 | 1.1784 | 1.3914 | 1.2119 | 172,546 | 14.944 |
| t0102_base | 7630 | 1.2128 | 1.1259 | 1.0855 | 1.2729 | 1.1821 | 1.3974 | 1.2171 | 207,463 | 14.857 |
| t1231_a0_base_s1 | 7630 | 1.2134 | 1.1289 | 1.0834 | 1.2754 | 1.1804 | 1.3988 | 1.2179 | 204,664 | 14.742 |
| t1231_a0_base_s2 | 7630 | 1.2145 | 1.1265 | 1.0847 | 1.2770 | 1.1825 | 1.4018 | 1.2193 | 204,664 | 15.119 |

| | comparison | Δ mean | class | Δ last-3 | tokens/s ratio | Δ time-adjusted | Δ time-adjusted (4500-6000) | Δ math | Δ en_web | Δ zh_web | Δ code | Δ wiki |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | gdn2 - gdn_wide: same parameters and FLOPs (the mechanism, main) | +0.0006 | no clear difference | +0.0003 | 0.760 | +0.0219 | +0.0198 | -0.0025 | +0.0033 | +0.0003 | +0.0032 | -0.0012 |
| b | gdn2 - kda: the channel-wise erase and write gates on top of KDA | -0.0001 | no clear difference | -0.0003 | 0.858 | +0.0117 | +0.0105 | +0.0013 | -0.0007 | -0.0003 | -0.0003 | -0.0007 |
| c | kda - reference: channel-wise decay against the scalar one | -0.0065 | lower | -0.0067 | 0.832 | +0.0078 | +0.0064 | -0.0104 | -0.0021 | -0.0080 | -0.0031 | -0.0089 |
| d | gdn_wide - reference: +19% non-embedding parameters in the FFN | -0.0073 | lower | -0.0073 | 0.939 | -0.0024 | -0.0029 | -0.0067 | -0.0061 | -0.0086 | -0.0066 | -0.0083 |
| s1 | gdn2 - reference (support) | -0.0067 | lower | -0.0070 | 0.714 | +0.0195 | +0.0169 | -0.0091 | -0.0028 | -0.0083 | -0.0034 | -0.0096 |
| s2 | gdn2 - t0102_base, both seed 1234 (support) | -0.0055 | lower | -0.0056 | 0.714 | +0.0207 | +0.0181 | -0.0074 | -0.0042 | -0.0051 | -0.0040 | -0.0067 |
| s3 | kda - t0102_base, both seed 1234 (support) | -0.0053 | lower | -0.0052 | 0.832 | +0.0090 | +0.0075 | -0.0087 | -0.0035 | -0.0048 | -0.0037 | -0.0060 |
| s4 | gdn_wide - t0102_base, both seed 1234 (support) | -0.0061 | lower | -0.0058 | 0.939 | -0.0012 | -0.0017 | -0.0049 | -0.0075 | -0.0054 | -0.0072 | -0.0054 |
| s5 | t0102_base - reference: the same-seed base against the 12-31 seeds (support) | -0.0012 | no clear difference | -0.0015 | 1.000 | -0.0012 | -0.0012 | -0.0018 | +0.0014 | -0.0033 | +0.0007 | -0.0029 |

Adoption rule (registered): s5 is no clear difference, so c, d and s1 are read against reference; coefficients b - 0.839 d and c - 0.155 d.
- slope 3000-6000: Gated DeltaNet-2 candidate: False (a lower False, time-adjusted < 0 False, b - coef d = +0.0060); KDA candidate: False (c lower True, time-adjusted < 0 False, c - coef d = -0.0054, s3 not higher True).
- slope 4500-6000: Gated DeltaNet-2 candidate: False (a lower False, time-adjusted < 0 False, b - coef d = +0.0060); KDA candidate: False (c lower True, time-adjusted < 0 False, c - coef d = -0.0054, s3 not higher True).
- A candidate needs a second seed before any adoption, and a main-line decision a throughput measurement at the main shape.
