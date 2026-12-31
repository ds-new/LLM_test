#!/bin/bash
# 2026-12-29 14:50 check: derive abl_rows_1450.py (the step-21000 rows of tables/stage1_layer0_ablation.csv) from
# abl_rows_1045.py once chain C had fixed the variants: ab6_1450_vars.txt floorall_h0,zero_h0,floorall_h5,zero_h5 (the same
# as 10:45), and the 0.95 branch ran posall (h0 0.9579 > 0.95; b095_1450.txt), which abl_rows_1045.py (and its source
# abl_rows_0235.py) has no label for, so its file and label are added here. New file; abl_rows_1045.py stays unchanged.
set -e
cd /root/autodl-tmp/lm05b_agents
if [ -e abl_rows_1450.py ]; then echo "exists: abl_rows_1450.py"; exit 1; fi
sed -e 's/20000/21000/g' \
    -e "/^d6, r6 = load('ablate6_21000_floorall_h0-zero_h0-floorall_h5-zero_h5.json')$/a d6b, r6b = load('ablate6_21000_posall.json')   # 0.95 branch (b095_1450.txt: h0 0.9579 > 0.95)" \
    -e "s/^for name, r in (('ablate4', r4), ('ablate5', r5), ('ablate6', r6)):$/for name, r in (('ablate4', r4), ('ablate5', r5), ('ablate6', r6), ('ablate6b', r6b)):/" \
    -e "/^ ('ablate6', 'zero_h5'): ('head 5 only', 'zero'),$/a \ ('ablate6b', 'posall'): ('layer 0, every floored position set to g=0', 'posall')," \
    -e "s/^src = {'ablate3': r3, 'ablate4': r4, 'ablate5': r5, 'ablate6': r6}$/src = {'ablate3': r3, 'ablate4': r4, 'ablate5': r5, 'ablate6': r6, 'ablate6b': r6b}/" \
    abl_rows_1045.py > abl_rows_1450.py
grep -q "ablate6_21000_posall.json" abl_rows_1450.py && grep -q "('ablate6b', 'posall')" abl_rows_1450.py && grep -q "'ablate6b': r6b}" abl_rows_1450.py && grep -q "('ablate6b', r6b)):" abl_rows_1450.py || { echo "posall lines"; exit 1; }
! grep -q '20000' abl_rows_1450.py || { echo "old step"; exit 1; }
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" abl_rows_1450.py
echo made
