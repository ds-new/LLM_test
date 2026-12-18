#!/bin/bash
# CPU-only dry run of the v3 data build (no GPU, no scoring, no model): build into r2-sft3/v3dry/data, real token lengths,
# independent line-by-line re-check of every arithmetic line, and what the textbook solution itself scores on the gate's
# simulation columns (M1 / 12-10 classical probes; reading existing rows only).
A=/root/autodl-tmp; TOOLS=$A/r2-sft3/tools; D=$A/r2-sft3/v3dry; HC=$A/r2-hostcheck; KIT=$A/r2-sft3/v3kit; TRUSTED=$A/r2-deploy61/trusted
mkdir -p $D; set +u; source $A/r2-env61.sh >/dev/null 2>&1
export R2_TASKSET=v6 MAX_PROMPT_LENGTH=5120 R2_RUNTIME_DIR=$TRUSTED/runtime
cd $TRUSTED || exit 9
t0=$SECONDS; rm -rf $D/data
nice -n 5 python $TOOLS/build_sft_data_v3.py --out $D/data --k-tun 4 --k-des 1 --k-est 1 --reserve-per-cell 10 > $D/data.log 2>&1; echo "BUILD rc=$? ($((SECONDS-t0)) s)"
grep -v v6_l3_preflight $D/data.log | tail -n 2 | cut -c1-600
echo "DATA sha256 $(sha256sum $D/data/sft.jsonl | cut -c1-64) rows $(wc -l < $D/data/sft.jsonl) bytes $(stat -c %s $D/data/sft.jsonl)"
python3 -c "
import json;m=json.load(open('$D/data/manifest.json'))
print('MANIFEST', {k:m[k] for k in ('samples','drops','tasks','trainval_excluded','recipe','resampled_draws','calc_relerr_max','clipped_sample_fraction')}, 'reserved', m['reserved']['count'], 'failures', m['classical_failures']['count'], 'script', m['script_sha256'][:16])
print('LOGQ', {k:(v.get('p50'),v.get('std')) for k,v in m['log_quantiles'].items() if 'F-EST' not in k})"
t0=$SECONDS; nice -n 5 python $HC/tok3.py $D/data/sft.jsonl 2>&1 | grep -v v6_l3_preflight; echo "TOK ($((SECONDS-t0)) s)"
t0=$SECONDS; nice -n 5 python $KIT/test_v3.py --data $D/data/sft.jsonl > $D/recheck.json 2> $D/recheck.err; echo "RECHECK rc=$? ($((SECONDS-t0)) s) $(tail -n 1 $D/recheck.err | cut -c1-200)"
python3 -c "
import json
for l in open('$D/recheck.json'):
    if l.startswith('{') and '"lines_checked"' in l:
        r=json.loads(l); print('RECHECK', {k:r[k] for k in ('rows','by_family','parse_ok','clean_ok','calc_ok','lines_checked','relerr_max','kinds','pct_range','digit_mode_of_this_data','variant_count_spread_max')})"
python $HC/gate_baseline.py 2>&1 | grep -v v6_l3_preflight
echo __V3DRY__
