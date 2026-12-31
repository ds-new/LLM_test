| run | role | tokens | 8-task mean | vs 28612 | 7 tasks without BoolQ | openbookqa acc_norm | lambada | piqa | hellaswag (norm) | winogrande | arc_easy | arc_challenge (norm) | social_iqa | boolq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e28612 | ours, final (criterion) | 30.0B | 49.29 | +0.00 | 47.83 | 36.8 | 37.59 | 66.54 | 43.08 | 54.22 | 63.30 | 29.27 | 40.84 | 59.51 |
| dd300m_step45787 | DataDecide-300M final (criterion reference) | 30.0B | 49.26 | -0.03 | 47.57 | 33.6 | 35.78 | 68.77 | 43.57 | 52.17 | 62.71 | 30.20 | 39.76 | 61.10 |
| e22889 | ours, end of stage 1, before the anneal | 24.0B | 48.64 | -0.65 | 46.69 | 33.8 | 36.46 | 66.97 | 42.69 | 51.70 | 61.20 | 28.24 | 39.56 | 62.29 |
| eavg4 | ours, average of the last 4 checkpoints | 30.0B | 49.14 | -0.15 | 47.67 | 36.8 | 37.14 | 66.21 | 42.92 | 54.22 | 62.96 | 29.35 | 40.89 | 59.45 |
| eA23289 | ours, 400-step anneal arm A | 24.4B | 48.80 | -0.49 | 46.96 | 35.4 | 36.43 | 66.59 | 43.44 | 53.83 | 61.03 | 27.13 | 40.28 | 61.71 |
| eB23289 | ours, 400-step anneal arm B (the adopted mix) | 24.4B | 48.36 | -0.94 | 46.45 | 35.0 | 36.04 | 66.27 | 43.03 | 53.91 | 59.89 | 26.28 | 39.76 | 61.68 |
| eArep23289 | ours, arm A repeated | 24.4B | 49.31 | +0.02 | 47.51 | 34.8 | 37.03 | 66.70 | 44.33 | 53.83 | 61.49 | 28.33 | 40.89 | 61.90 |
| pythia410m_step143000 | Pythia-410M final | 300B | 48.50 | -0.80 | 46.77 | 29.4 | 51.64 | 66.70 | 40.62 | 53.28 | 51.89 | 24.32 | 38.95 | 60.58 |
| pythia410m_step19000 | Pythia-410M step19000 | 39.8B | 44.37 | -4.93 | 43.06 | 28.6 | 44.07 | 62.84 | 35.17 | 50.99 | 47.69 | 22.18 | 38.49 | 53.52 |
| pythia410m_step14000 | Pythia-410M step14000 (same tokens as ours) | 29.4B | 43.58 | -5.71 | 41.95 | 28.4 | 38.89 | 63.17 | 33.24 | 51.85 | 46.38 | 22.27 | 37.82 | 55.05 |
| dd530m_step32500 | DataDecide-530M step32500 (about our training compute; mid-schedule) | 29.8B | 50.59 | +1.30 | 49.02 | 35.6 | 38.52 | 68.82 | 46.34 | 52.01 | 64.77 | 32.08 | 40.58 | 61.59 |
| dd530m_step57776 | DataDecide-530M final | 53.0B | 52.34 | +3.05 | 51.42 | 36.2 | 41.43 | 71.49 | 50.38 | 54.38 | 67.93 | 33.36 | 40.99 | 58.78 |

Wrapper path, DataDecide-300M at fp32 (descriptive; EVAL_DTYPE=fp32): 8-task mean 49.48 (bf16 run of the same path: 49.41; ours native bf16 autocast: 48.93).
