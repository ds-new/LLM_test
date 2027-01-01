# 06:05 check: instance outputs (copied verbatim from the instance logs in /root/autodl-tmp/lm05b_agents/; the red team cannot reach the instance)

## rec_0600.log (check_0600_rec.py; EXPORT line omitted, its 100 rows are in tables/stage1_train_curve.csv steps 12040-13030, EXPORT_SHA b756b6e123a8e475 matches the table rebuilt in the container)
last 13030 12-28 06:06:57 loss 2.7209 tokens 13662945280
post 12030: n 100 loss mean 2.7270 gn mean 0.1398 max 0.2209 at 12430 over thr 2 thr mean 0.2049 logz mean 3.13
tok/s median 71413 | max mem 67.39 | update ratio 0.0034-0.0037
seg 10672-10971 n 30 loss 2.7453 gn 0.153 max 0.195 thr 0.216 logz 3.69 over 0
seg 10972-11271 n 30 loss 2.7454 gn 0.149 max 0.208 thr 0.217 logz 3.57 over 0
seg 11272-11571 n 30 loss 2.7366 gn 0.143 max 0.193 thr 0.212 logz 3.45 over 0
seg 11572-11871 n 30 loss 2.7341 gn 0.149 max 0.205 thr 0.212 logz 3.35 over 0
seg 11872-12171 n 30 loss 2.7315 gn 0.143 max 0.200 thr 0.204 logz 3.25 over 1
seg 12172-12471 n 30 loss 2.7289 gn 0.147 max 0.221 thr 0.210 logz 3.19 over 1
seg 12472-12771 n 30 loss 2.7255 gn 0.137 max 0.187 thr 0.204 logz 3.11 over 0
seg 12772-13071 n 26 loss 2.7218 gn 0.134 max 0.184 thr 0.201 logz 3.04 over 0
loss line alert False | best complete segment so far 2.7255
OLS 12140-13030 n 90 slope per 300 steps -0.0031 +- 0.0017
grad 100-step windows ['12631-12730 0.137', '12731-12830 0.132', '12831-12930 0.140', '12931-13030 0.127'] | latest / previous 300 steps 0.930
max jump over previous-200 mean 0.0362 at 12400
loss mean100 at 12230 2.7338 / 12430 2.7319 / 12630 2.7213 / 12830 2.7246 / 13030 2.7203
Over-threshold records since the restart (separate query): 5 [(8410, 0.2183, 0.217), (8690, 0.2131, 0.2123), (10450, 0.2262, 0.226), (12070, 0.1998, 0.1903), (12260, 0.2144, 0.1904)]; since restart n 537 gn mean 0.1491 max 0.2335

## status (separate commands, 06:06-06:08)
processes: 131162 bash scripts/launch_stage1_v3.sh; 131166 bash scripts/run_train.sh ... --set z_loss=1e-4; 131170 python -m torch.distributed.run ... (etimes 79400 s at about 06:08)
logs/stage1_launch3.log: 1 line with "attempt" ("[run] attempt 0 on 2 GPU(s), log .../train_20261227_080455_131166.log"); train log: 0 traceback, 0 lines matching nan|inf
df -h: /root/autodl-tmp 130G size, 89G used, 42G avail (69%); / 30G, 27G used, 3.8G avail (88%)
checkpoints (du -sh): 4000 4.2G, 5000 4.2G, 6000 4.2G, 7671 4.2G, 10000 2.0G, 11000 2.0G, 12000 4.2G, 13000 4.2G
wandb_pack.log: "2026-12-28 05:57:12 lm05b: 3 runs, 3.7M"; lm05b_wandb_latest.tar.gz 3,831,260 bytes, 05:57

## val rows (check_0600_val.py)
{"step": 12000, "time": 1798393988.58582, "val/en_web/bpb": 0.86315, "val/zh_web/bpb": 1.0805, "val/code/bpb": 0.94919, "val/math/bpb": 0.76963, "val/wiki/bpb": 1.19804, "val/mean_bpb": 0.9721}
{"step": 13000, "time": 1798408772.97613, "val/en_web/loss": 2.59428, "val/en_web/bpb": 0.86104, "val/zh_web/loss": 3.76351, "val/zh_web/bpb": 1.0782, "val/code/loss": 2.79488, "val/code/bpb": 0.94691, "val/math/loss": 1.37877, "val/math/bpb": 0.76766, "val/wiki/loss": 3.62041, "val/wiki/bpb": 1.19285, "val/mean_bpb": 0.96933}

## ckpt_0600.log (check_1340_ckpt.py 13000 12000)
layer 0 A by head: [645.7, 0.0, 0.0, 0.1, 22.0, 49.2, 0.3, 0.1, 0.0, 0.0, 0.5, 16.4, 0.0, 1.6, 8.3, 1.7]
layer 0 softplus(dt_bias) by head: [0.728, 0.001, 0.008, 0.0, 0.056, 0.151, 0.001, 0.001, 0.016, 0.006, 0.001, 0.219, 0.004, 0.0, 0.183, 0.0]
max over the other 17 layers: [(19.6, 4, 7, 0.003), (18.0, 1, 3, 0.025)]
head-0 A_log step 13000 vs 12000: bitwise equal True (6.470259189605713 vs 6.470259189605713, dtype torch.float32)
embedding row-norm mean 10.8974 | norm of the mean row 3.0058
final_norm gain (1+w) mean 0.5403 min 0.1981 max 1.3044
embed sqrt(sum v) total 3.507e-02
norm sqrt(sum v) total 1.296e-01, top3 [('final_norm.weight', '1.055e-01'), ('blocks.23.pre_mlp_norm.weight', '5.155e-02'), ('blocks.6.input_norm.weight', '1.833e-02')]
gdn_conv sqrt(sum v) total 7.402e-03; gdn_scalar 7.068e-04 (top blocks.17.mixer.A_log 2.906e-04, blocks.17.mixer.dt_bias 2.835e-04); gdn_gate 1.341e-03
(12000 values from the 02:00 check: embed 0.0348, norm 0.141, final_norm 0.115, L23 pre_mlp_norm 0.0563, gdn_scalar 7.68e-4, gdn_gate 1.39e-3, gdn_conv 7.80e-3; layer-0 A h4 28.8 h5 50.9 h11 17.2 h14 9.3; softplus h0 0.953 h4 0.072 h5 0.155 h11 0.225 h14 0.193; embedding row norm 10.47, mean row 2.80; final_norm gain mean 0.555)

## floor_0600.log (check_0940_floor.py 13000; frequency-weighted layer-0 floored share per head)
[0.832, 0.0, 0.0, 0.0, 0.715, 0.853, 0.0, 0.0, 0.0, 0.0, 0.0, 0.903, 0.0, 0.0, 0.908, 0.0]
mean floored log-decay per head: [-16.65, ..., -14.36 (h4), -17.08 (h5), ..., -18.11 (h11), ..., -18.25 (h14)]
wq_0600.log: layer-0 in_proj_a row norms by head: [76.2, 6.3, 3.6, 3.9, 21.4, 33.5, 3.3, 4.6, 7.6, 6.5, 2.9, 10.9, 8.0, 3.8, 10.1, 3.4]

## qkchan2_0600.log (rotary pair bound max over pairs i/i+32; non-rotary per-channel product max)
12000: L03 6.123 (16/48) ch117 3.011 | L07 3.656 (15/47) ch195 2.957 | L11 9.038 (16/48) ch76 4.108 | L15 6.262 (17/49) ch247 2.642 | L19 6.575 (17/49) ch174 2.880 | L23 4.926 (15/47) ch231 2.407
13000: L03 6.324 (16/48) ch117 3.097 | L07 3.862 (19/51) ch195 3.012 | L11 8.942 (16/48) ch76 4.167 | L15 6.505 (17/49) ch247 2.708 | L19 6.919 (17/49) ch174 2.895 | L23 5.058 (15/47) ch231 2.419
changes: L03 +3.3%, L07 +5.6% (pair 15/47 -> 19/51), L11 -1.1%, L15 +3.9%, L19 +5.2%, L23 +2.7%
gain23_0600.log: 12000 L23 pre_mlp_norm gain mean 0.6536 min 0.1184 max 1.0750 | 13000 mean 0.6348 min 0.1235 max 1.0776

## floor2_0600.log (check_0200_floor2.py 7671 12000 13000; per token id, frequency-weighted)
head 0 | floored {7671: 0.5217, 12000: 0.8097, 13000: 0.8324} | g<-5 {0.522, 0.8102, 0.8327} | flips 12000->13000: into 3248 ids (0.0248 of tokens), out 133 ids (0.0021) | floored at 13000 not at 7671: 0.3107 of tokens, of these g at 7671 < -5 for 0.001; top new: ' size', 'ology', 'ars', ' longer', '天', '石', ' reason', '，以', ')(', '``'
head 4 | floored {0.5854, 0.7412, 0.7153} | g<-5 {0.5887, 0.7446, 0.7196} | into 406 ids (0.0029), out 1780 ids (0.0287) | since 7671: 0.1313, g at 7671 < -5 for 0.023
head 5 | floored {0.5354, 0.8213, 0.8532} | g<-5 {0.5361, 0.8237, 0.8545} | into 4676 ids (0.0341), out 148 ids (0.0022) | since 7671: 0.3180, g at 7671 < -5 for 0.002; top new: '。' (1367.7 per million), ' least', 'ance', '来', '里', '会', ' longer', '无', '着', ' force'
head 11 | floored {0.9062, 0.9117, 0.9027} | g<-5 {0.9127, 0.9147, 0.907} | into 1154 ids (0.0034), out 3375 ids (0.0124) | since 7671: 0.0177, g at 7671 < -5 for 0.198
head 14 | floored {0.8708, 0.9125, 0.9081} | g<-5 {0.8839, 0.9164, 0.9152} | into 1009 ids (0.0057), out 3521 ids (0.0101) | since 7671: 0.0441, g at 7671 < -5 for 0.236

## extsum_0600.log (5 fixed sequences, check_1750_ext_diag.py 12000 13000)
en_web | 3.1501->3.1553 | logz 3.03->2.73 | logit max 8.7->7.7 | attn max 24.6 (L11) | +1.0 L03 | L03/L11/L19 19.2/24.9/20.1 -> 20.2/24.6/20.3 | L19 sink 0.560->0.574 | L0 decay 0.712->0.710
zh_web | 3.6303->3.6167 | 5.49->4.84 | 11.3->10.7 | max 32.4 (L11) | +0.4 L03 | 20.1/33.1/20.7 -> 20.5/32.4/20.5 | 0.477->0.475 | 0.844->0.847
code | 3.2590->3.2706 | 2.96->2.69 | 8.9->7.9 | max 31.2 (L11) | +0.9 L15 | 20.4/31.0/23.4 -> 20.8/31.2/23.8 | 0.441->0.460 | 0.706->0.703
math | 1.7707->1.7342 | 2.91->2.84 | 10.2->9.9 | max 32.1 (L11) | +1.2 L07 | 20.7/31.9/20.2 -> 21.1/32.1/20.2 | 0.635->0.616 | 0.708->0.707
wiki | 4.4143->4.4356 | 3.78->3.36 | 9.1->9.0 | max 25.9 (L07) | +0.4 L03 | 19.7/24.9/19.3 -> 20.1/24.8/19.5 | 0.638->0.652 | 0.821->0.821
overall max attention logit at 13000: 32.4 (zh_web); largest 1000-step rise 1.2 (math); L23 max 19.2 -> 19.0; positive logit max 11.3 -> 10.7
L07 per sequence 12000 -> 13000: en 24.6->24.2, zh 28.3->26.4, code 26.9->27.0, math 28.2->29.4, wiki 26.3->25.9

## diag3_0600.log + heads_0600.log (20 sequences; outside layer 0)
13000 top floored shares outside layer 0: [(0.1481, 5, 12), (0.0746, 1, 3), (0.0255, 1, 15), (0.0167, 1, 14), (0.0098, 4, 8), (0.0095, 2, 15)]; above 1%: 4; with any floored token: 29
13000 layer 0 (20 sequences) floored per head h0 0.771 h4 0.614 h5 0.791 h11 0.83 h14 0.836
L5 h12 share 7671 0.2936 11000 0.1400 12000 0.2153 13000 0.1481 | g<-5 at 13000 0.7570 | A 10000-13000 17.9 17.8 18.4 17.6
L1 h3 share 0.1238 0.0525 0.0458 0.0746 | g<-5 0.7356 | A 17.1 17.3 17.3 18.0 FLAG
L1 h15 0.1003 0.0301 0.0414 0.0255 | 0.5068 | 14.3 14.0 14.2 14.0
L1 h14 0.0943 0.0274 0.0212 0.0167 | 0.5312 | 13.3 12.8 12.8 12.5
L4 h8 0.0147 0.0080 0.0089 0.0098 | 0.5260 | 8.7 8.7 8.7 8.5
L2 h15 0.0154 0.0137 0.0062 0.0095 | 0.4350 | 11.9 11.9 11.6 12.0
L2 h4 0.0177 0.0040 0.0041 0.0069 | 0.3620 | 11.9 12.0 12.1 12.2 FLAG
L2 h13 0.0087 0.0050 0.0055 0.0064 | 0.5186 | 7.2 7.0 7.0 6.9
L1 h13 0.0003 0.0016 0.0016 0.0020 | 0.1905 | 14.7 15.1 15.3 15.4 FLAG
L1 h1 0.0015 0.0019 0.0024 0.0016 | 0.0979 | 16.8 16.9 17.4 17.5 FLAG
rule of 22:50 (vs 7671): any head > its 7671 share + 0.05: [] | heads < 1% at 7671 now > 1%: []
measurement-only flags (item 3): [(1, 3, 'A up three times'), (2, 4, 'A up three times'), (1, 13, 'A up three times'), (1, 1, 'A up three times'), (2, 2, 'A up three times')]
largest A outside layer 0 at 13000: 19.58 (L4 h7), 18.05 (L1 h3), 17.84 (L21 h5), 17.61 (L5 h12)
g<-5 share history 7671/11000/12000/13000: L5h12 0.9135/0.7457/0.8316/0.7570; L1h3 0.7589/0.6640/0.6038/0.7356; L1h15 0.6679/0.5882/0.6232/0.5068; L1h14 0.7553/0.5340/0.5489/0.5312; L2h4 0.3797/0.3042/0.3137/0.3620; L1h13 0.2005/0.1674/0.1624/0.1905; L1h1 0.1454/0.1135/0.1349/0.0979; L2h2 0.0271/0.0257/0.0269/0.0225

## sink20_0600.log (20 sequences, first 512 tokens; mean +- se)
12000 sink {'L03': 0.034+-0.004, 'L07': 0.447+-0.029, 'L11': 0.381+-0.024, 'L15': 0.449+-0.029, 'L19': 0.517+-0.036, 'L23': 0.052+-0.007}; doc_sink {0.055, 0.502, 0.429, 0.502, 0.576, 0.074}
13000 sink {0.036+-0.005, 0.443+-0.029, 0.375+-0.024, 0.442+-0.028, 0.507+-0.035, 0.048+-0.007}; doc_sink {0.059+-0.010, 0.498+-0.029, 0.422+-0.026, 0.494+-0.028, 0.565+-0.033, 0.070+-0.010}
max logit over the 20 sequences 12000 {21.0, 28.7, 33.1, 23.8, 23.4, 19.2} -> 13000 {21.7, 29.4, 32.4, 23.8, 23.8, 19.1}
paired doc_sink changes: L03 +0.0034+-0.0012, L07 -0.0036+-0.0033, L11 -0.0065+-0.0035, L15 -0.0076+-0.0024, L19 -0.0110+-0.0038, L23 -0.0040+-0.0028
paired plain sink changes: L03 +0.0016+-0.0009, L07 -0.0044+-0.0033, L11 -0.0059+-0.0034, L15 -0.0075+-0.0023, L19 -0.0098+-0.0036, L23 -0.0039+-0.0028

## l03_0600.log (check_2155_l03.py 3 117 12000 13000; 20 sequences, 1024 tokens, causal + doc mask)
12000 per-head max [15.0, 15.6, 14.2, 15.2, 20.6, 21.0, 16.1, 16.3] | head-max mean 15.20 | p99.9 15.47 | global max 21.05 (en_web_1 head 5); ch117 contributes 1.43; separator k energy ch117 0.0663 (rank 1), other positions 0.0155
13000 per-head max [15.1, 14.2, 14.5, 16.0, 20.2, 21.7, 17.2, 16.1] | head-max mean 15.35 | p99.9 15.68 | global max 21.71 (zh_web_3 head 5, query 246, key 158); ch117 contributes 1.99; separator k energy ch117 0.0699 (rank 1), other positions 0.0177

## ablate3_13000.log (8 windows x 1024 tokens per domain; NLL nats/token; paired diff vs base, se over 8 windows)
13000 base {'en_web': 2.6685, 'zh_web': 3.6827, 'code': 3.1353, 'math': 2.213, 'wiki': 3.9247} overall 3.1248
13000 zero (heads 0,4,5,11,14 output zeroed) overall +0.0965 se 0.0123 | en +0.1112 zh +0.0658 code +0.0812 math +0.1304 (se 0.0481) wiki +0.0938
13000 zeroctl (heads 1,2,3,6,7) overall +0.1220 se 0.0081 | en +0.1130 zh +0.1516 code +0.0988 math +0.1182 wiki +0.1282
(12000: base 3.1248 {en 2.6517, zh 3.6943, code 3.1342, math 2.2143, wiki 3.9294}; zero +0.0921; zeroctl +0.1164; 10000 zero +0.0935)
