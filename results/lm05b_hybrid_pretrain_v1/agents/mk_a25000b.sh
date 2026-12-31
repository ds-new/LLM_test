#!/bin/bash
# 2026-12-30 N = 25000 analysis (container only): derive abl_rows_a25000.py (the step-25000 rows of
# tables/stage1_layer0_ablation.csv) from abl_rows_a24000.py as mk_a24000b.sh did: steps 24000 -> 25000, the posall comment,
# the ablate6 file name for this check's set (ab6_a25000_vars.txt floorall_h0,zero_h0,floorall_h5,zero_h5), and the two
# head-11 label lines removed (h11 is below its line at 25000, so chain C ran no head-11 variants). New file; abl_rows_a24000.py is unchanged.
set -e
SRC=$1; OUT=$2
if [ -e "$OUT" ]; then echo "exists: $OUT"; exit 1; fi
sed -e 's/24000/25000/g' \
    -e 's/(b095_a25000\.txt: h0 0\.9815 > 0\.95)/(b095_a25000.txt: h0 0.9816 > 0.95)/' \
    -e 's/ablate6_25000_floorall_h0-zero_h0-floorall_h5-zero_h5-floorall_h11-zero_h11\.json/ablate6_25000_floorall_h0-zero_h0-floorall_h5-zero_h5.json/' \
    -e "/^ ('ablate6', 'floorall_h11'): ('head 11, every position set to the -20 floor', 'floorall_h11'),\$/d" \
    -e "/^ ('ablate6', 'zero_h11'): ('head 11 only', 'zero'),\$/d" \
    "$SRC" > "$OUT"
grep -q "ablate6_25000_posall.json')   # 0.95 branch (b095_a25000.txt: h0 0.9816 > 0.95)" "$OUT"
grep -q "ablate6_25000_floorall_h0-zero_h0-floorall_h5-zero_h5.json" "$OUT"
! grep -q 'h11' "$OUT" && ! grep -q '24000' "$OUT"
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$OUT"
echo made
