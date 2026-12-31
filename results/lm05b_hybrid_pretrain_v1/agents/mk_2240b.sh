#!/bin/bash
# 2026-12-29 stage-1 end check: derive abl_rows_2240.py (the step-22889 rows of tables/stage1_layer0_ablation.csv) from
# abl_rows_1900.py once chain C had fixed the variants: ab6_2240_vars.txt floorall_h0,zero_h0,floorall_h5,zero_h5 (the same
# as 19:00; the 21:10 decision keeps h5 in the set), and the 0.95 branch ran posall again (h0 0.9811 > 0.95; b095_2240.txt),
# whose file and label abl_rows_1900.py already has; only the steps and the comment of the posall line change. New file;
# abl_rows_1900.py stays unchanged.
set -e
cd /root/autodl-tmp/lm05b_agents
if [ -e abl_rows_2240.py ]; then echo "exists: abl_rows_2240.py"; exit 1; fi
sed -e 's/22000/22889/g' \
    -e 's/(b095_1900\.txt: h0 0\.9734 > 0\.95)/(b095_2240.txt: h0 0.9811 > 0.95)/' \
    abl_rows_1900.py > abl_rows_2240.py
grep -q "ablate6_22889_posall.json')   # 0.95 branch (b095_2240.txt: h0 0.9811 > 0.95)" abl_rows_2240.py && grep -q "('ablate6b', 'posall')" abl_rows_2240.py || { echo "posall lines"; exit 1; }
! grep -q '22000' abl_rows_2240.py && ! grep -q '1900' abl_rows_2240.py || { echo "old step or name"; exit 1; }
[ "$(diff abl_rows_1900.py abl_rows_2240.py | grep -c '^[<>]')" -ge 2 ] || { echo "diff"; exit 1; }
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" abl_rows_2240.py
echo made
