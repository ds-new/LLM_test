#!/bin/bash
# 2026-12-30 N = 24000 analysis (container only): derive abl_rows_a24000.py (the step-24000 rows of
# tables/stage1_layer0_ablation.csv) from abl_rows_2240.py as mk_2240b.sh did: steps 22889 -> 24000, the posall comment,
# the ablate6 file name for this check's set (ab6_a24000_vars.txt floorall_h0,zero_h0,floorall_h5,zero_h5,floorall_h11,zero_h11),
# and the two head-11 labels (wording from abl_rows_2230h11.py). New file; abl_rows_2240.py is unchanged.
set -e
SRC=$1; OUT=$2
if [ -e "$OUT" ]; then echo "exists: $OUT"; exit 1; fi
sed -e 's/22889/24000/g' \
    -e 's/(b095_2240\.txt: h0 0\.9811 > 0\.95)/(b095_a24000.txt: h0 0.9815 > 0.95)/' \
    -e 's/ablate6_24000_floorall_h0-zero_h0-floorall_h5-zero_h5\.json/ablate6_24000_floorall_h0-zero_h0-floorall_h5-zero_h5-floorall_h11-zero_h11.json/' \
    -e "s/^ ('ablate6', 'zero_h5'): ('head 5 only', 'zero'),\$/ ('ablate6', 'zero_h5'): ('head 5 only', 'zero'),\n ('ablate6', 'floorall_h11'): ('head 11, every position set to the -20 floor', 'floorall_h11'),\n ('ablate6', 'zero_h11'): ('head 11 only', 'zero'),/" \
    "$SRC" > "$OUT"
grep -q "ablate6_24000_posall.json')   # 0.95 branch (b095_a24000.txt: h0 0.9815 > 0.95)" "$OUT"
grep -q "ablate6_24000_floorall_h0-zero_h0-floorall_h5-zero_h5-floorall_h11-zero_h11.json" "$OUT"
grep -q "('ablate6', 'floorall_h11'): ('head 11, every position set to the -20 floor', 'floorall_h11')," "$OUT"
grep -q "('ablate6', 'zero_h11'): ('head 11 only', 'zero')," "$OUT"
! grep -q '22889' "$OUT" && ! grep -q '2240' "$OUT"
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$OUT"
echo made
