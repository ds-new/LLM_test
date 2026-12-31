#!/bin/bash
# 2026-12-29 06:40 check: derive abl_rows_0640.py (the step-19000 rows of tables/stage1_layer0_ablation.csv) from
# abl_rows_0235.py once chain C had fixed the single-head variants (ab6_0640_vars.txt: floorall_h0,zero_h0,floorall_h5,zero_h5,
# the same as 02:35; the 0.95 branch ran nothing, b095_0640.txt). New file; abl_rows_0235.py stays unchanged.
set -e
cd /root/autodl-tmp/lm05b_agents
if [ -e abl_rows_0640.py ]; then echo "exists: abl_rows_0640.py"; exit 1; fi
sed 's/18000/19000/g' abl_rows_0235.py > abl_rows_0640.py
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" abl_rows_0640.py
echo made
