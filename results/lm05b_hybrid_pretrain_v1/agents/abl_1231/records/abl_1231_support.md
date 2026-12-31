Final step 7630; reference 1.2139 (seeds 1.2134, 1.2145); gap 0.0011; threshold 0.0033

| run | mean BPB | delta | G1 | last-3 delta | tokens/s (median) | log Z level | largest rise | stable-phase rise | cooldown climb |
|---|---|---|---|---|---|---|---|---|---|
| t1231_a0_base_s1 | 1.2134 |  | seed |  | 204664 | 14.742 | 0.201 | 0.070 | 0.765 |
| t1231_a0_base_s2 | 1.2145 |  | seed |  | 204664 | 15.119 | 0.229 | 0.101 | 0.892 |
| t1231_a4_value_residual | 1.2057 | -0.0083 | lower (better) | -0.0086 | 204243 | 14.731 | 0.206 | 0.091 | 0.991 |
| t1231_a5_peri_ln | 1.2099 | -0.0040 | lower (better) | -0.0044 | 202477 | 14.758 | 0.211 | 0.103 | 0.942 |
| t1231_a6_xsa | 1.2128 | -0.0012 | no clear difference | -0.0015 | 203344 | 14.850 | 0.224 | 0.100 | 0.907 |
| t1231_a7_relu2_pm | 1.2073 | -0.0066 | lower (better) | -0.0069 | 207888 | 14.964 | 0.202 | 0.100 | 0.933 |
| t1231_a8_zloss | 1.2130 | -0.0009 | no clear difference | -0.0013 | 204365 | 13.644 | 0.112 | 0.032 | 0.325 |
| t1231_a8_zloss_1e-4 | 1.2115 | -0.0025 | no clear difference | -0.0026 | 205956 | 5.456 | 0.110 | 0.041 | -2.211 |

z-loss manipulation check, t1231_a8_zloss: holds (level 13.644, largest rise 0.112; smaller seed values 14.742, 0.201)
z-loss manipulation check, t1231_a8_zloss_1e-4: holds (level 5.456, largest rise 0.110; smaller seed values 14.742, 0.201)

CPU jobs beside the queue: 201-document scoring chain 11:04-11:49; watch_switch poller from 11:35:06 (read only, light); proposal v3: c3sel 12:49:09-12:49:41 and the registry sha256 12:49:09-12:50, lane A 12:56:08-15:14:51, lane B 12:56:09-14:03:16, lane C 14:03:16-14:03:27, c3pair and c3sub 15:22:55-15:23:13; ModelScope upload 16:33:53-16:34:59 (network and about one core); all at nice 19, scans with ionice -c3, at most two heavy CPU jobs at once
