Reference 1.2139 BPB (mean of the 12-31 seeds at step 7630), seed gap 0.0011, threshold 0.0033; lower is better.

| run | step | mean | math | en_web | zh_web | code | wiki | last-3 mean | tokens/s | log Z |
|---|---|---|---|---|---|---|---|---|---|---|
| t0101_l2_mid4x2 | 7630 | 1.1990 | 1.1044 | 1.0744 | 1.2610 | 1.1713 | 1.3839 | 1.2034 | 155,540 | 14.759 |
| t0101_l3_dense12 | 7630 | 1.1894 | 1.1021 | 1.0624 | 1.2502 | 1.1600 | 1.3724 | 1.1938 | 151,749 | 14.906 |
| t0101_l1_loop4x2 (running) | 500 | 1.5969 | 1.5214 | 1.3915 | 1.6996 | 1.4763 | 1.8959 | 1.5969 | 0 | 13.122 |
| t0101_l0_dense4 (running) | 500 | 1.5938 | 1.5169 | 1.3923 | 1.6953 | 1.4755 | 1.8889 | 1.5938 | 0 | 12.918 |
| t1231_a8_zloss | 7630 | 1.2130 | 1.1259 | 1.0850 | 1.2736 | 1.1818 | 1.3989 | 1.2173 | 204,365 | 13.644 |
| t1231_a0_base_s1 | 7630 | 1.2134 | 1.1289 | 1.0834 | 1.2754 | 1.1804 | 1.3988 | 1.2179 | 204,664 | 14.742 |
| t1231_a0_base_s2 | 7630 | 1.2145 | 1.1265 | 1.0847 | 1.2770 | 1.1825 | 1.4018 | 1.2193 | 204,664 | 15.119 |

| | comparison | Δ mean | class | Δ last-3 | Δ math | Δ en_web | Δ zh_web | Δ code | Δ wiki |
|---|---|---|---|---|---|---|---|---|---|
| a | l2 - l3: same FLOPs and executed pattern (what sharing the weights costs) | +0.0096 | higher | +0.0095 | +0.0023 | +0.0121 | +0.0108 | +0.0113 | +0.0115 |
| b | l2 - reference: same parameters, 1.30 x FLOPs (what reusing the blocks buys) | -0.0149 | lower | -0.0152 | -0.0233 | -0.0096 | -0.0151 | -0.0102 | -0.0164 |
| c | l1 - reference: same FLOPs, half the non-embedding parameters | unfinished | – | – | – | – | – | – | – |
| d | l1 - l0: same parameters (what the second pass buys) | unfinished | – | – | – | – | – | – | – |
| s1 | l3 - reference (support) | -0.0245 | lower | -0.0248 | -0.0256 | -0.0217 | -0.0260 | -0.0215 | -0.0279 |
| s2 | l0 - reference (support) | unfinished | – | – | – | – | – | – | – |
| s3 | l2 - t1231_a8_zloss, both seed 1234 (support) | -0.0140 | lower | -0.0139 | -0.0215 | -0.0106 | -0.0125 | -0.0105 | -0.0150 |
| s4 | l1 - t1231_a8_zloss, both seed 1234 (support) | unfinished | – | – | – | – | – | – | – |
