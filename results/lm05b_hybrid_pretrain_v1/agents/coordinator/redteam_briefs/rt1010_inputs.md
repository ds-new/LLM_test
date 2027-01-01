# 10:10 check: instance outputs (copied verbatim from the instance by the main agent; EXPORT rows of rec_1010.log are in tables/stage1_train_curve.csv, sha of the export block verified 362226ed1ab633f5)

## val_1010.log (last two rows)
{"step": 13000, "time": 1798408772.97613, "val/en_web/loss": 2.59428, "val/en_web/bpb": 0.86104, "val/zh_web/loss": 3.76351, "val/zh_web/bpb": 1.0782, "val/code/loss": 2.79488, "val/code/bpb": 0.94691, "val/math/loss": 1.37877, "val/math/bpb": 0.76766, "val/wiki/loss": 3.62041, "val/wiki/bpb": 1.19285, "val/mean_bpb": 0.96933}
{"step": 14000, "time": 1798423550.49369, "val/en_web/loss": 2.58683, "val/en_web/bpb": 0.85857, "val/zh_web/loss": 3.75332, "val/zh_web/bpb": 1.07528, "val/code/loss": 2.79086, "val/code/bpb": 0.94554, "val/math/loss": 1.38007, "val/math/bpb": 0.76839, "val/wiki/loss": 3.61278, "val/wiki/bpb": 1.19033, "val/mean_bpb": 0.96762}

## rec_1010.log (check_1010_rec.py = check_0600_rec.py with 12030->13030, 12230->13230; summary lines)
last 14020 12-28 10:10:47 loss 2.7273 tokens 14701035520
post 13030: n 99 loss mean 2.7197 gn mean 0.1281 max 0.1922 at 13090 over thr 0 thr mean 0.1992 logz mean 2.93
tok/s median 71441 | max mem 67.39 | update ratio 0.0034-0.0037
seg 12472-12771 n 30 loss 2.7255 gn 0.137 max 0.187 thr 0.204 logz 3.11 over 0
seg 12772-13071 n 30 loss 2.7219 gn 0.132 max 0.184 thr 0.203 logz 3.04 over 0
seg 13072-13371 n 30 loss 2.7215 gn 0.134 max 0.192 thr 0.196 logz 2.98 over 0
seg 13372-13671 n 30 loss 2.7202 gn 0.120 max 0.186 thr 0.202 logz 2.93 over 0
seg 13672-13971 n 30 loss 2.7180 gn 0.132 max 0.192 thr 0.200 logz 2.89 over 0
seg 13972-14271 n 5 loss 2.7139 gn 0.129 max 0.148 thr 0.190 logz 2.86 over 0
loss line alert False | best complete segment so far 2.7180
OLS 13130-14020 n 90 slope per 300 steps -0.0017 +- 0.0015
grad 100-step windows ['13621-13720 0.127', '13721-13820 0.127', '13821-13920 0.138', '13921-14020 0.126'] | latest / previous 300 steps 0.965
max jump over previous-200 mean 0.0269 at 13870
loss mean100 at 13230 2.7218
loss mean100 at 13430 2.7180
loss mean100 at 13630 2.7149
loss mean100 at 13830 2.7129
loss mean100 at 14020 2.7173
EXPORT_SHA 362226ed1ab633f5 rows 99

## status (10:10-10:32)
processes 131162 bash scripts/launch_stage1_v3.sh, 131166 bash scripts/run_train.sh, 131170 python -m torch.distributed.run; elapsed 95259 s at 10:32:24
df: /dev/md127 130G 95G 36G 73% /root/autodl-tmp ; overlay 30G 27G 3.8G 88% /
ckpt: 4.2G step_00004000, 4.2G 5000, 4.2G 6000, 4.2G 7671, 2.0G 10000, 2.0G 12000, 4.2G 13000, 4.2G 14000
wandb packs: 09:57:16 lm05b 4114725 B; 10:27:17 lm05b 4150348 B (ablations 3626644 B)

## ckpt_1010.log (check_1340_ckpt.py 14000 13000)
ckpt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00014000/ gdn_a_max 620.0
layer 0 A by head: [645.7, 0.0, 0.0, 0.1, 21.2, 41.4, 0.3, 0.1, 0.0, 0.0, 0.5, 16.6, 0.0, 1.6, 8.2, 1.7]
layer 0 softplus(dt_bias) by head: [0.647, 0.001, 0.008, 0.0, 0.055, 0.129, 0.001, 0.001, 0.016, 0.006, 0.001, 0.225, 0.004, 0.0, 0.188, 0.0]
max over the other 17 layers: [(19.9, 4, 7, 0.003), (17.9, 5, 12, 0.083)]
head-0 A_log step 14000 vs 13000: bitwise equal True (6.470259189605713 vs 6.470259189605713, dtype torch.float32)
embedding row-norm mean 11.3055 | norm of the mean row 3.2118
final_norm gain (1+w) mean 0.5246 min 0.1803 max 1.3525
embed sqrt(sum v) total 3.528e-02, top3 [('embed.weight', '3.528e-02')]
norm sqrt(sum v) total 1.244e-01, top3 [('final_norm.weight', '9.827e-02'), ('blocks.23.pre_mlp_norm.weight', '4.918e-02'), ('blocks.15.input_norm.weight', '2.119e-02')]
gdn_conv sqrt(sum v) total 7.351e-03, top3 [('blocks.0.mixer.conv_weight', '4.864e-03'), ('blocks.10.mixer.conv_weight', '1.949e-03'), ('blocks.6.mixer.conv_weight', '1.894e-03')]
gdn_scalar sqrt(sum v) total 7.997e-04, top3 [('blocks.17.mixer.A_log', '3.642e-04'), ('blocks.17.mixer.dt_bias', '3.556e-04'), ('blocks.13.mixer.A_log', '1.933e-04')]
gdn_gate sqrt(sum v) total 1.375e-03, top3 [('blocks.17.mixer.in_proj_a.weight', '8.865e-04'), ('blocks.10.mixer.in_proj_b.weight', '3.354e-04'), ('blocks.16.mixer.in_proj_b.weight', '2.581e-04')]

## floor_1010.log (check_0940_floor.py 14000; tail)
step 14000 layer-0 share of tokens (by stage-1 frequency) at the -20 floor, per head: [0.866, 0.0, 0.0, 0.0, 0.738, 0.857, 0.0, 0.0, 0.0, 0.0, 0.0, 0.907, 0.0, 0.0, 0.901, 0.0]
step 14000 mean floored log-decay per head: [-17.32, -0.0, -0.01, -0.0, -14.79, -17.16, -0.0, -0.0, -0.0, -0.0, -0.0, -18.23, -0.0, -0.0, -18.13, -0.0]
step 14000 a_proj(x) frequency-weighted 5/50/95% quantiles, heads 0 4 5 11 14: [[-136.18, 1173.43, 2864.98], [-76.51, 232.3, 639.29], [-61.32, 476.49, 1181.6], [-17.51, 65.92, 113.79], [-15.64, 48.61, 78.72]]

## floor2_1010.log (check_0200_floor2.py 7671 13000 14000)
head 0 | floored share {7671: 0.5217, 13000: 0.8324, 14000: 0.866} | g<-5 share {7671: 0.522, 13000: 0.8327, 14000: 0.8663}
   flips 13000->14000: into floor 4497 ids (0.0338 of tokens), out of floor 24 ids (0.0002) | floored at 14000 but not at 7671: 18344 ids (0.3444 of tokens); of these, g at 7671 < -5 for 0.001 by frequency
   top-10 newly floored 13000->14000 (id, text, per million): [(3475, 'If', 204.3), (490, '会', 120.9), (764, '说', 120.6), (590, '就', 115.4), (1341, '，是', 112.1), ...]
head 4 | floored share {7671: 0.5854, 13000: 0.7153, 14000: 0.7379} | g<-5 share {7671: 0.5887, 13000: 0.7196, 14000: 0.7404}
   flips 13000->14000: into floor 2532 ids (0.0235 of tokens), out of floor 78 ids (0.0009) | floored at 14000 but not at 7671: 9291 ids (0.1533 of tokens); of these, g at 7671 < -5 for 0.021
   top-10: [(365, '在', 662.4), (352, '是', 464.1), (492, '）', 295.4), (1777, '——', 238.2), ...]
head 5 | floored share {7671: 0.5354, 13000: 0.8532, 14000: 0.8574} | g<-5 share {7671: 0.5361, 13000: 0.8545, 14000: 0.8582}
   flips 13000->14000: into floor 2100 ids (0.0119 of tokens), out of floor 639 ids (0.0077) | floored at 14000 but not at 7671: 18399 ids (0.3223 of tokens); of these, g at 7671 < -5 for 0.002
head 11 | floored share {7671: 0.9062, 13000: 0.9027, 14000: 0.9075} | g<-5 share {7671: 0.9127, 13000: 0.907, 14000: 0.9131}
   flips 13000->14000: into floor 3931 ids (0.0098 of tokens), out of floor 947 ids (0.0050) | floored at 14000 but not at 7671: 4334 ids (0.0202 of tokens); of these, g at 7671 < -5 for 0.191
   top-10: [(745, '；', 274.3), ...]
head 14 | floored share {7671: 0.8708, 13000: 0.9081, 14000: 0.9013} | g<-5 share {7671: 0.8839, 13000: 0.9152, 14000: 0.9085}
   flips 13000->14000: into floor 1711 ids (0.0042 of tokens), out of floor 2206 ids (0.0110) | floored at 14000 but not at 7671: 8986 ids (0.0392 of tokens); of these, g at 7671 < -5 for 0.256

## wq_1010.log
14000 final_norm gain (1+w) mean 0.5246 min 0.1803 max 1.3525 | embed row norm mean 11.3055 p99 13.858 max 17.483 | norm of mean row 3.2118
14000 L07 q(1+w) mean 1.587 max 2.299 | k mean 1.566 max 2.251 || L11 q(1+w) mean 1.669 max 3.195 | k mean 1.653 max 2.862 || L15 q(1+w) mean 1.515 max 2.511 | k mean 1.501 max 2.884 || L19 q(1+w) mean 1.477 max 3.958 | k mean 1.451 max 2.511
14000 layer-0 in_proj_a row norms by head: [76.2, 7.0, 4.3, 4.0, 21.8, 33.7, 3.3, 4.8, 8.2, 7.2, 2.9, 11.5, 8.6, 3.8, 10.6, 3.4]

## qkchan2_1010.log (check_2155_qkchan2.py 13000 14000; summary lines)
L03 gain bound 13000 -> 14000: 6.324 -> 6.607 (+4.5%), pair 16/48 -> pair 16/48
L07 gain bound 13000 -> 14000: 3.862 -> 4.097 (+6.1%), pair 19/51 -> pair 18/50
L11 gain bound 13000 -> 14000: 8.942 -> 8.859 (-0.9%), pair 16/48 -> pair 16/48
L15 gain bound 13000 -> 14000: 6.505 -> 6.715 (+3.2%), pair 17/49 -> pair 17/49
L19 gain bound 13000 -> 14000: 6.919 -> 7.263 (+5.0%), pair 17/49 -> pair 17/49
L23 gain bound 13000 -> 14000: 5.058 -> 5.276 (+4.3%), pair 15/47 -> pair 15/47

## qkchan_1010.log (summary lines)
L03 per-channel max(q*k) 13000 -> 14000: 3.097 -> 3.301 (+6.6%), channel 117 -> 117
L07 per-channel max(q*k) 13000 -> 14000: 3.012 -> 3.016 (+0.2%), channel 195 -> 195
L11 per-channel max(q*k) 13000 -> 14000: 4.526 -> 4.404 (-2.7%), channel 48 -> 48
L15 per-channel max(q*k) 13000 -> 14000: 3.400 -> 3.414 (+0.4%), channel 8 -> 8
L19 per-channel max(q*k) 13000 -> 14000: 3.677 -> 3.738 (+1.7%), channel 41 -> 41
L23 per-channel max(q*k) 13000 -> 14000: 2.892 -> 2.934 (+1.5%), channel 42 -> 42
13000 L07 max(q)*max(k) 4.777 ; 14000 L07 max(q)*max(k) 5.173

## gain23_1010.log
13000 L23 pre_mlp_norm gain (1+w) mean 0.6348 min 0.1235 max 1.0776
14000 L23 pre_mlp_norm gain (1+w) mean 0.6173 min 0.1272 max 1.0769

## extsum_1010.log (check_0200_extsum.py ext_1010.log)
domain | nll 13000->14000 | logz | logit max | attn max logit per layer (b) | largest change | L03 L11 L19 max | L19 sink plain | L0 decay mean
en_web | 3.1553->3.1692 | 2.73->2.61 | 7.7->7.9 | max 25.2 (L07_A) | +1.0 L07_A | 20.2/24.6/20.3 -> 20.0/25.0/20.3 | 0.574->0.549 | 0.710->0.705
zh_web | 3.6167->3.5698 | 4.84->4.88 | 10.7->9.4 | max 32.9 (L11_A) | +0.8 L03_A | 20.5/32.4/20.5 -> 21.3/32.9/19.4 | 0.475->0.467 | 0.847->0.843
code | 3.2706->3.2638 | 2.69->2.54 | 7.9->7.8 | max 30.4 (L11_A) | +1.2 L03_A | 20.8/31.2/23.8 -> 22.0/30.4/22.4 | 0.460->0.444 | 0.703->0.698
math | 1.7342->1.7421 | 2.84->2.79 | 9.9->11.6 | max 32.0 (L11_A) | +1.1 L19_A | 21.1/32.1/20.2 -> 21.4/32.0/21.3 | 0.616->0.619 | 0.707->0.703
wiki | 4.4356->4.3531 | 3.36->3.56 | 9.0->9.2 | max 25.6 (L07_A) | +1.2 L03_A | 20.1/24.8/19.5 -> 21.3/25.2/19.7 | 0.652->0.655 | 0.821->0.802
overall max attention logit at 14000: 32.9 (zh_web); largest 1000-step rise 1.2 (wiki)
L23 max over domains: 13000 19.0 -> 14000 19.4
positive logit max over domains: 13000 10.7 -> 14000 11.6

## diag3_1010.log
14000 top floored shares outside layer 0 (share, layer, head): [(0.195, 5, 12), (0.0662, 1, 3), (0.0472, 1, 15), (0.0196, 1, 14), (0.0109, 2, 15), (0.0095, 4, 8)]
14000 number of (layer, head) outside layer 0 above 1%: 5; with any floored token: 33
14000 layer 0 floored share per head: [0.815, 0.0, 0.0, 0.0, 0.638, 0.792, 0.0, 0.0, 0.0, 0.0, 0.0, 0.841, 0.0, 0.0, 0.826, 0.0] | g < -5 share per head: [0.815, 0.0, 0.0, 0.0, 0.641, 0.794, 0.0, 0.0, 0.0, 0.0, 0.0, 0.851, 0.0, 0.0, 0.838, 0.0]

## heads_1010.log (new check_1010_heads.py; A checkpoints 10000/12000/13000/14000 since 11000 was deleted)
below_minus5_share present at [7671, 11000, 12000, 13000, 14000]
heads outside layer 0 with any floored token at 7671-14000: 50 | at 14000: 33
L1 h1 share 7671 0.0015 11000 0.0019 12000 0.0024 13000 0.0016 14000 0.0034 | g<-5 7671 0.1454 13000 0.0979 14000 0.1281 | A 16.8 17.4 17.5 17.5 (+3.9%)
L1 h3 share 7671 0.1238 11000 0.0525 12000 0.0458 13000 0.0746 14000 0.0662 | g<-5 7671 0.7589 13000 0.7356 14000 0.7025 | A 17.1 17.3 18.0 17.8 (+4.1%)
L1 h13 ... A 14.7 15.3 15.4 15.2 (+4.1%)
L1 h14 share 7671 0.0943 ... 14000 0.0196 | g<-5 7671 0.7553 13000 0.5312 14000 0.5542 | A 13.3 12.8 12.5 12.5 (-6.2%)
L1 h15 share 7671 0.1003 ... 14000 0.0472 | g<-5 7671 0.6679 13000 0.5068 14000 0.5864 | A 14.3 14.2 14.0 14.1 (-1.6%)
L2 h2 share 14000 0.0001 | g<-5 7671 0.0271 13000 0.0225 14000 0.0307 | A 12.5 12.9 13.1 13.2 (+5.8%) FLAG
L2 h4 ... A 11.9 12.1 12.2 12.0 (+1.1%); L2 h13 ... A 7.2 7.0 6.9 6.6 (-8.6%); L2 h15 ... A 11.9 11.6 12.0 11.9 (+0.2%)
L4 h7 share 0 | g<-5 0.0021 / 0.0015 / 0.0029 | A 18.9 19.4 19.6 19.9 (+5.2%) FLAG
L4 h8 ... A 8.7 8.7 8.5 8.6 (-1.1%)
L5 h9 share 0 | g<-5 0.0004 / 0.0006 / 0.0002 | A 4.6 4.8 4.8 4.9 (+5.2%) FLAG
L5 h12 share 7671 0.2936 11000 0.1400 12000 0.2153 13000 0.1481 14000 0.1950 | g<-5 7671 0.9135 13000 0.7570 14000 0.8073 | A 17.9 18.4 17.6 17.9 (+0.2%)
L6 h2 share 0 | g<-5 0 | A 7.4 7.7 7.7 7.9 (+5.8%) FLAG
L6 h4 share 0 | g<-5 0.0253 / 0.0146 / 0.0127 | A 12.3 12.7 12.8 13.0 (+5.6%) FLAG
L6 h10 share 0 | g<-5 0 | A 14.1 14.6 14.8 15.1 (+7.1%) FLAG
L9 h5 ... A 13.6 13.4 13.3 13.3 (-2.3%)
L18 h4 share 0 | g<-5 0.0023 / 0.0017 / 0.0012 | A 8.8 9.0 9.2 9.3 (+5.5%) FLAG
L20 h6 share 0 | g<-5 0.0017 / 0.0030 / 0.0028 | A 16.8 17.1 17.5 17.8 (+5.9%) FLAG
L22 h1 share 0 | g<-5 0.0001 / 0.0000 / 0.0000 | A 8.0 8.2 8.4 8.5 (+6.6%) FLAG
rule of 22:50 (vs 7671): any head > its 7671 share + 0.05: [] | heads < 1% at 7671 now > 1%: []
measurement-only flags (07:05 item 3): 9 heads, all (ii) 'A up three times, >= 5% in total': (2,2), (4,7), (5,9), (6,2), (6,4), (6,10), (18,4), (20,6), (22,1)
largest A outside layer 0 at 14000: [(19.85, 4, 7), (17.93, 5, 12), (17.83, 1, 3), (17.80, 21, 5)]

## sink20_1010.log (check_0600_sink20.py 13000 14000)
13000 max_logit max over the 20 sequences {'L03_A': 21.7, 'L07_A': 29.4, 'L11_A': 32.4, 'L15_A': 23.8, 'L19_A': 23.8, 'L23_A': 19.1}
14000 sink_share {'L03_A': '0.037+-0.005', 'L07_A': '0.440+-0.028', 'L11_A': '0.360+-0.022', 'L15_A': '0.443+-0.028', 'L19_A': '0.515+-0.036', 'L23_A': '0.046+-0.008'}
14000 max_logit max over the 20 sequences {'L03_A': 22.0, 'L07_A': 30.2, 'L11_A': 32.9, 'L15_A': 23.7, 'L19_A': 22.4, 'L23_A': 19.5}
paired change L03 sink_share 0.0015 +- 0.0008 | L07 -0.0031 +- 0.0026 | L11 -0.0147 +- 0.0038 | L15 0.0018 +- 0.0028 | L19 0.0074 +- 0.0041 | L23 -0.0022 +- 0.0021
paired change doc_sink: L03 0.0008 +- 0.0011 | L07 -0.0018 +- 0.0028 | L11 -0.0154 +- 0.0038 | L15 0.0014 +- 0.0028 | L19 0.0089 +- 0.0044 | L23 -0.0016 +- 0.0022

## logit6_1010.log (check_0850_logit6.py 13000 14000)
13000 L03 head-max mean 15.345 | p99.9 15.685 | global max 21.71 at zh_web_3 head 5 (query 246, key 158)
13000 L07 head-max mean 23.865 | p99.9 19.299 | global max 29.42 at math_0 head 3 (query 385, key 332)
13000 L11 head-max mean 23.147 | p99.9 18.939 | global max 32.43 at zh_web_0 head 5 (query 30, key 4)
13000 L15 head-max mean 18.991 | p99.9 15.207 | global max 24.97 at zh_web_2 head 5 (query 579, key 439)
13000 L19 head-max mean 18.653 | p99.9 15.622 | global max 23.79 at code_0 head 6 (query 464, key 157)
13000 L23 head-max mean 16.158 | p99.9 13.222 | global max 20.54 at math_2 head 3 (query 977, key 697)
14000 L03 head-max mean 15.609 | p99.9 15.899 | global max 21.99 at code_0 head 5 (query 319, key 266)
14000 L07 head-max mean 24.029 | p99.9 19.547 | global max 30.20 at math_1 head 3 (query 223, key 161)
14000 L11 head-max mean 22.984 | p99.9 19.130 | global max 32.89 at zh_web_0 head 5 (query 33, key 7)
14000 L15 head-max mean 18.931 | p99.9 15.129 | global max 23.72 at math_1 head 5 (query 212, key 150)
14000 L19 head-max mean 18.685 | p99.9 15.666 | global max 22.40 at code_0 head 6 (query 464, key 157)
14000 L23 head-max mean 16.234 | p99.9 13.384 | global max 19.96 at en_web_1 head 3 (query 878, key 875)
13000->14000 L03 head-max mean +1.71% | p99.9 +1.36% | global max +0.27 per 1000 steps | no flag
13000->14000 L07 head-max mean +0.69% | p99.9 +1.29% | global max +0.78 per 1000 steps | no flag
13000->14000 L11 head-max mean -0.70% | p99.9 +1.01% | global max +0.46 per 1000 steps | no flag
13000->14000 L15 head-max mean -0.32% | p99.9 -0.51% | global max -1.25 per 1000 steps | no flag
13000->14000 L19 head-max mean +0.17% | p99.9 +0.29% | global max -1.38 per 1000 steps | no flag
13000->14000 L23 head-max mean +0.47% | p99.9 +1.23% | global max -0.58 per 1000 steps | no flag

## qkall_1010.log (check_0600_qkall.py 12000 13000 14000)
L03 bound 6.607 | components rising >5% twice: 3 (of 224), of which >= 50% of the bound: 2
   pair 17/49 4.339 -> 4.660 -> 4.980 (+7.4%, +6.9%) share of bound 0.75
   pair 18/50 3.516 -> 3.719 -> 4.024 (+5.8%, +8.2%) share of bound 0.61
   ch 105 1.543 -> 1.651 -> 1.766 (+7.0%, +7.0%) share of bound 0.27
L07 bound 4.097 | components rising >5% twice: 1 (of 224), of which >= 50% of the bound: 1
   pair 18/50 3.542 -> 3.834 -> 4.097 (+8.3%, +6.9%) share of bound 1.00
L11 bound 8.859 | components rising >5% twice: 1 (of 224), of which >= 50% of the bound: 1
   pair 18/50 5.233 -> 5.639 -> 5.993 (+7.8%, +6.3%) share of bound 0.68
L15 bound 6.715 | components rising >5% twice: 0 (of 224)
L19 bound 7.263 | components rising >5% twice: 0 (of 224)
L23 bound 5.276 | components rising >5% twice: 2 (of 224), of which >= 50% of the bound: 1
   pair 19/51 3.378 -> 3.731 -> 4.104 (+10.5%, +10.0%) share of bound 0.78
   ch 229 1.908 -> 2.020 -> 2.146 (+5.9%, +6.2%) share of bound 0.41

## flip_1010.log (new check_1010_flip.py 2:2,4:7,5:9,6:2,6:4,6:10,18:4,20:6,22:1 13000 14000; 20 sequences x 1024 positions)
L2 h2 | floored 13000 0.0002 -> 14000 0.0001 | g<-5 0.0225 -> 0.0307 | into 0.0127 out 0.0045 (net +0.0082) | g quantiles 5/50/95 [-3.78, -0.92, -0.09] -> [-4.15, -0.91, -0.09]
L4 h7 | floored 0 -> 0 | g<-5 0.0015 -> 0.0029 | into 0.0020 out 0.0005 (net +0.0014) | [-1.53, -0.25, -0.03] -> [-1.65, -0.26, -0.03]
L5 h9 | floored 0 -> 0 | g<-5 0.0006 -> 0.0002 | into 0.0002 out 0.0006 | [-1.14, -0.15, -0.02] -> [-1.05, -0.13, -0.01]
L6 h2 | floored 0 -> 0 | g<-5 0 -> 0 | [-1.01, -0.42, -0.11] -> [-1.1, -0.46, -0.12]
L6 h4 | floored 0 -> 0 (one position onto floor) | g<-5 0.0146 -> 0.0127 | into 0.0064 out 0.0083 | [-3.4, -1.14, -0.27] -> [-3.35, -1.17, -0.29]
L6 h10 | floored 0 -> 0 | g<-5 0 -> 0 | [-1.02, -0.23, -0.04] -> [-1.11, -0.25, -0.04]
L18 h4 | floored 0 -> 0 | g<-5 0.0017 -> 0.0012 | into 0.0005 out 0.0010 | [-1.48, -0.15, -0.02] -> [-1.34, -0.15, -0.02]
L20 h6 | floored 0 -> 0 | g<-5 0.0030 -> 0.0028 | into 0.0015 out 0.0017 | [-1.36, -0.2, -0.03] -> [-1.3, -0.19, -0.03]
L22 h1 | floored 0 -> 0 | g<-5 0 -> 0 | [-0.11, -0.02, -0.0] -> [-0.12, -0.02, -0.0]

## ablate3_14000.log (check_2155_ablate3.py 14000 base,zero,zeroctl 8)
14000 base NLL per domain (mean of 8 windows) {'en_web': 2.6581, 'zh_web': 3.6633, 'code': 3.106, 'math': 2.2158, 'wiki': 3.9059} | overall 3.1098
14000 zero NLL per domain {'en_web': 2.7846, 'zh_web': 3.7418, 'code': 3.201, 'math': 2.3286, 'wiki': 4.0} | overall 3.2112
14000 zeroctl NLL per domain {'en_web': 2.7816, 'zh_web': 3.8276, 'code': 3.2157, 'math': 2.328, 'wiki': 4.0382} | overall 3.2382
14000 zero paired diff: en 0.1264 se 0.0179 | zh 0.0785 se 0.0061 | code 0.0950 se 0.0153 | math 0.1128 se 0.0371 | wiki 0.0941 se 0.0078 | overall 0.1013 se 0.0112
14000 zeroctl paired diff: en 0.1234 se 0.0120 | zh 0.1643 se 0.0116 | code 0.1097 se 0.0096 | math 0.1122 se 0.0128 | wiki 0.1323 se 0.0172 | overall 0.1284 se 0.0083

## did201_select.log (new check_1010_did201.py --select)
selection: 3769 in-range en val docs, 201 duplicated, 201 clean matched (16s)
duplicated docs 201 (scored tokens 129709, median 620) | clean docs 201 (scored tokens 129709, median 620) | no overlap: True

## refs_1010.log (new check_1010_refs.py, eval venv, offline; safetensors headers only, no repo code run)
transformers 5.27.1
datadecide-fwedu-530m_step32500 | allenai/DataDecide-fineweb-edu-530M@step32500-seed-default commit 706a9b2a5ec9 | SOURCE bytes 2394356249, files now 2394352842 (DIFF -3407) | tensors 99, params 597.7M {'F32': 597.7} | tokenizer vocab 50280
   config: model_type hf_olmo, architectures ['OLMoForCausalLM'], auto_map no
osr001-0.4b-dclm_iter6000 | open-sci/open-sci-ref-v0.01-0.4b-dclm-300B-4096@iter_0006000 commit e2808ea2e4c9 | SOURCE bytes 810574713, files now 810571098 (DIFF -3615) | tensors 398, params 403.6M {'BF16': 403.6} | tokenizer vocab 50277
osr001-0.4b-dclm_iter8000 | ...@iter_0008000 commit da0929f9ca76 | SOURCE bytes 810574714, files now 810571098 (DIFF -3616) | 398, 403.6M
osr001-0.4b-nemotron-hq_iter6000 | open-sci/open-sci-ref-v0.01-0.4b-nemotron-hq-300B-4096@iter_0006000 commit a52566c26c88 | SOURCE bytes 810574742, files now 810571133 (DIFF -3609) | 398, 403.6M
osr001-0.4b-nemotron-hq_iter8000 | ...@iter_0008000 commit 6f3923a22f0b | SOURCE bytes 810574742, files now 810571133 (DIFF -3609) | 398, 403.6M
   (all four osr: model_type opensci, auto_map yes; same sample ids for "The capital of France is Paris." [510, 5347, 273, 6181, 310, 7785, 15] in both tokenizers)
native olmo / olmo2 in this transformers: True True
hf_olmo package (ai2-olmo) installed: False
names the open-sci remote code imports, all present in 5.27.1: ALL_LAYERNORM_LAYERS, AttentionMaskConverter, deprecate_kwarg, Unpack, ROPE_INIT_FUNCTIONS, StaticCache, FlashAttentionKwargs, ALL_ATTENTION_FUNCTIONS
modeling_opensci.py sha256[:16] identical in all four folders: b109e576f07ee065; grep for os/subprocess/requests/urllib/socket/exec(/eval(/open(/pickle/torch.load: only torch and transformers imports found
DataDecide config.json: d_model 1344, n_heads 16, n_layers 16, mlp_ratio 8 (ff_out [1344, 5376]), swiglu, rope theta 10000, rms with affine, eps 1e-6, no bias, attention_layer_norm false, norm_after false, weight_tying false, embedding_size 50304, vocab_size 50280, max_sequence_length 2048
open-sci config.json: hidden 1024, 22 layers, 16 heads (head_dim 64), intermediate 3840, attention_bias true, mlp_bias true, qk_layernorm true, tie_word_embeddings true, vocab 50304, rope theta 10000; _name_or_path ".../open-sci-ref_model-0.4b_data-DCLM_tokenizer-GPT-NeoX-2_samples-300B_global_bs-1000_context-4096_schedule-WSD_lr-4e-3_warmup-25000_machine-LEONARDO_14270775/hf/iter_0008000"
DataDecide README hyperparameter table, 530M row: batch 448, hidden 1,344, LR 2.8e-03, 530.1M, heads 16, layers 16, training steps 57,786, tokens trained 53.0B ("All models finish training at a token to parameter ratio of 100")

## ablate4_14000.log (check_0200_ablate4.py 14000 pos,cf 8; paired against base from ablate3_14000.json)
14000 pos NLL per domain {'en_web': 2.6585, 'zh_web': 3.6637, 'code': 3.1068, 'math': 2.2167, 'wiki': 3.9054} | overall 3.1102 | replaced 32447 of 158530 floored (token, head) pairs
14000 cf NLL per domain {'en_web': 2.658, 'zh_web': 3.6631, 'code': 3.1061, 'math': 2.2166, 'wiki': 3.9062} | overall 3.1100 | replaced 38804 of 158530 floored (token, head) pairs
14000 pos paired diff: en 0.0004 se 0.0007 | zh 0.0004 se 0.0003 | code 0.0008 se 0.0004 | math 0.0008 se 0.0006 | wiki -0.0005 se 0.0002 | overall 0.0004 se 0.0002
14000 cf paired diff: en -0.0001 se 0.0001 | zh -0.0002 se 0.0002 | code 0.0000 se 0.0005 | math 0.0007 se 0.0003 | wiki 0.0003 se 0.0002 | overall 0.0002 se 0.0001

## script hashes (sha256[:16], identical on the instance and in the package)
check_1010_heads.py dfbf3689c1244c14 | check_1010_did.py be32e8ec2c7ba106 | check_1010_chainA.sh 65aaf9f14c5bb1d7 | check_1010_chainB.sh 274a8471e5390aa7 | check_1010_chainC.sh 11d8aec24ab0ec34 | check_1010_chainD.sh 4fa284db78ca1d12 | check_1010_rec.py ff804ef69e15c6dd | check_1010_gain23.py 77cf94333376a64c | check_1010_sink20.py 1a6102aa413755b1 | check_1010_dupnll.py adbdc33824ed6b54 | check_1010_flip.py 880ca767e438d621 | check_1010_refs.py b4d9bc278058ccfb | check_1010_did201.py b3e70d973d1f7f54 | check_0850_logit6.py c6fc93d37bcfd3a1
