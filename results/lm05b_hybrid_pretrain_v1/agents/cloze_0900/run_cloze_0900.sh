#!/bin/bash
# 2026-12-31 cloze evaluation, main path (registered 12-31 decision; v0900 after rt_check_0830, v3 10:10 after
# rt_check_0930). The official lm-eval CLI (lm_eval 0.4.13 in envs/lm05b_eval), --model hf, one set of settings for
# every model:
#   --model_args pretrained=<folder>,dtype=float32,trust_remote_code=True,use_kernels=False,use_cache=False,
#                max_length=2048[,tokenizer=<folder>]
#   (Pythia's step folders have no tokenizer files: RC_TOKENIZER=<pythia>/main; trust_remote_code only matters for the
#   lm05b export's floored GDN code), 0-shot, batch size 32 unless RC_BATCH says otherwise, default prompts and
#   metrics, no BOS or prefix override (lm-eval's add_bos_token=None: each tokenizer's own default), --log_samples.
# Environment: env_0900.sh (env -i: offline, USE_HUB_KERNELS=NO, full-fp32 Triton dot products in a fresh cache,
#   NVIDIA_TF32_OVERRIDE=0, HF_HOME and TMPDIR on the data disk), python -I, started from an empty working folder, one
#   GPU per run.
# usage: bash run_cloze_0900.sh GPU NAME MODEL_DIR
#   optional environment: RC_LIMIT (--limit, smoke tests only), RC_BATCH (default 32), RC_TASKS (default the 9 tasks),
#   RC_TOKENIZER (a tokenizer folder)
# Needs: the folder's pre-check eval/cloze_0900/records/precheck_<key>.json (precheck_0900.py; ok, no special token added,
#   the same tokenizer argument); for an lm05b export also its verify_0900.json passed on the very files now there
#   (every file's sha256 equal to the exporter's record and to the check's).
# Output: /root/autodl-tmp/eval/cloze_0900/NAME/ (lm-eval's results and samples files), NAME.log, NAME.gpu.txt
# Exit: 0 done and the output complete; 2 refused before running; 3 GPU busy, a training process, or the process list
#   unreadable; 4 lm-eval returned 0 but its output is incomplete or, for an lm05b export, the floor evidence lines are
#   missing or wrong; otherwise lm-eval's own exit code.
set -u
R=/root/autodl-tmp; O=$R/eval/cloze_0900; HERE=$R/lm05b_agents/cloze_0900
GPU=${1:-}; NAME=${2:-}; M=${3:-}
LIMIT=${RC_LIMIT:-}; BS=${RC_BATCH:-32}; TOK=${RC_TOKENIZER:-}
TASKS=${RC_TASKS:-lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,social_iqa,boolq,openbookqa}
PY=$R/envs/lm05b_eval/bin/python
no() { echo "refused: $*"; exit 2; }
case $GPU in 0|1) ;; *) no "GPU must be 0 or 1" ;; esac
[[ $NAME =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || no "bad NAME"
for p in "$M" "$TOK"; do
  [ -z "$p" ] && continue
  [[ $p =~ ^/root/autodl-tmp/[A-Za-z0-9._/-]+$ ]] && [[ $p != *..* ]] || no "bad path $p"
done
[ -n "$M" ] && [ -f "$M/config.json" ] || no "no config.json in '$M'"
[ -z "$TOK" ] || [ -f "$TOK/tokenizer_config.json" ] || no "no tokenizer_config.json in $TOK"
[[ $BS =~ ^[0-9]+$ ]] || no "bad RC_BATCH"
[ -z "$LIMIT" ] || [[ $LIMIT =~ ^[0-9]+$ ]] || no "bad RC_LIMIT"
[[ $TASKS =~ ^[a-z_]+(,[a-z_]+)*$ ]] || no "bad RC_TASKS"
[ -f "$HERE/env_0900.sh" ] || no "no $HERE/env_0900.sh"
mkdir -p "$O/records"
for p in "$O/$NAME" "$O/$NAME.log" "$O/$NAME.gpu.txt"; do [ -e "$p" ] && no "$p exists"; done
KEY=$(echo "$M" | tr '/' '_')
PRE=$O/records/precheck_$KEY.json
python3 -I - "$PRE" "$TOK" "$M" <<'EOF' || no "pre-check $PRE missing, failed, adds special tokens, made with another tokenizer argument, or the folder's files changed since"
import hashlib, json, os, sys
p = json.load(open(sys.argv[1]))
def folder_sha(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        q = os.path.join(d, fn)
        if os.path.isfile(q) and fn != 'verify_0900.json':
            h = hashlib.sha256()
            with open(q, 'rb') as f:
                for c in iter(lambda: f.read(1 << 24), b''):
                    h.update(c)
            out[fn] = h.hexdigest()
    return out
ok = p.get('ok') is True and p.get('adds_special_tokens') is False and (p.get('tokenizer_dir') or '') == sys.argv[2]
ok = ok and p.get('model_files_sha256') == folder_sha(sys.argv[3])
ok = ok and (not sys.argv[2] or p.get('tokenizer_files_sha256') == folder_sha(sys.argv[2]))
sys.exit(0 if ok else 1)
EOF
EXPORT=0
if [ -f "$M/lm05b_export.json" ]; then  # an lm05b export runs only after its check passed on the very files now there
  EXPORT=1
  python3 -I - "$M" <<'EOF' || no "$M: verify_0900.json missing or failed, or the folder's files differ from the records"
import hashlib, json, os, sys
m = os.path.realpath(sys.argv[1])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''):
            h.update(c)
    return h.hexdigest()
e = json.load(open(os.path.join(m, 'lm05b_export.json')))
v = json.load(open(os.path.join(m, 'verify_0900.json')))
rec = e['files_sha256']
present = sorted(os.listdir(m))
ok = sorted(set(present) - {'lm05b_export.json', 'verify_0900.json'}) == sorted(rec)
ok = ok and all(sha(os.path.join(m, fn)) == h for fn, h in rec.items())
ok = ok and v.get('pass') is True and v.get('export') == m and v.get('files_sha256') == rec
ok = ok and v.get('export_info_sha256') == sha(os.path.join(m, 'lm05b_export.json'))
sys.exit(0 if ok else 1)
EOF
fi
avail=$(df -B1 --output=avail "$R" | tail -1 | tr -d ' ')
[[ $avail =~ ^[0-9]+$ ]] && [ "$avail" -ge $((3 * 1024 ** 3)) ] || no "less than 3 GiB free on the data disk"
q() { CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; \
      CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; }
used=$(CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
apps=$(CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || apps=unreadable
napps=$(printf '%s' "$apps" | grep -c .)
if ! { [[ $used =~ ^[0-9]+$ ]] && [ "$used" -le 2048 ] && [ "$napps" = 0 ]; }; then
  { q; date '+%F %T refused: busy'; } > "$O/refused_${NAME}_$(date +%s).txt" 2>&1
  echo "refused: GPU $GPU busy (${used:-?} MiB, apps: ${apps:-none})"; exit 3
fi
plist=$(ps -ww -eo pid,args) || { echo "refused: cannot read the process list"; exit 3; }
if echo "$plist" | grep -E 'lm05b[.]trai[n]|run_trai[n]' > /dev/null; then echo "refused: a training process is running"; exit 3; fi
{ q; date '+%F %T before'; } > "$O/$NAME.gpu.txt" 2>&1
W=$O/.work_$NAME; mkdir "$W" || no "cannot make $W"
MA="pretrained=$M,dtype=float32,trust_remote_code=True,use_kernels=False,use_cache=False,max_length=2048${TOK:+,tokenizer=$TOK}"
{ echo "$(date '+%F %T') start $NAME on GPU $GPU: $M (limit ${LIMIT:-none}, batch $BS, tasks $TASKS)"
  echo "run_cloze_0900.sh $(sha256sum "$0" | cut -c1-16), env_0900.sh $(sha256sum "$HERE/env_0900.sh" | cut -c1-16), model_args $MA"; } \
  | tee "$O/$NAME.log"
( while sleep 120; do { q; date '+%F %T during'; } >> "$O/$NAME.gpu.txt" 2>&1; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2> /dev/null' EXIT
( cd "$W" && bash "$HERE/env_0900.sh" "$GPU" "$PY" -I -m lm_eval --model hf --model_args "$MA" --tasks "$TASKS" \
    --num_fewshot 0 --batch_size "$BS" --device cuda:0 --log_samples --output_path "$O/$NAME" ${LIMIT:+--limit "$LIMIT"} ) \
    >> "$O/$NAME.log" 2>&1 < /dev/null
rc=$?
kill "$SAMPLER" 2> /dev/null; wait "$SAMPLER" 2> /dev/null; trap - EXIT
{ q; date '+%F %T after'; } >> "$O/$NAME.gpu.txt" 2>&1
rmdir "$W" 2> /dev/null
if [ $rc = 0 ]; then
  python3 -I - "$O/$NAME" "$TASKS" "$O/$NAME.log" "$EXPORT" <<'EOF' || rc=4
import glob, json, os, re, sys
run, tasks, log, export = sys.argv[1], sys.argv[2].split(','), sys.argv[3], sys.argv[4] == '1'
bad = []
res = glob.glob(os.path.join(run, '**', 'results_*.json'), recursive=True)
if len(res) != 1:
    bad.append('%d results files' % len(res))
else:
    r = json.load(open(res[0])).get('results', {})
    bad += ['no result for %s' % t for t in tasks if t not in r]
for t in tasks:
    n = glob.glob(os.path.join(run, '**', 'samples_%s_*.jsonl' % t), recursive=True)
    if len(n) != 1 or os.path.getsize(n[0]) == 0:
        bad.append('%d samples files for %s' % (len(n), t))
if export:
    text = open(log, errors='replace').read()
    first = re.findall(r'\[lm05b_floor\] first call: entry=chunk floor=20\.0 device=cuda:0 [^\n]*', text)
    if len(first) != 1:
        bad.append('%d first-call lines on cuda:0 with floor 20' % len(first))
    elif 'env=USE_HUB_KERNELS:NO,TRITON_F32_DEFAULT:ieee,FLA_TRIL_PRECISION:ieee,NVIDIA_TF32_OVERRIDE:0,' not in first[0]:
        bad.append('first-call line shows another environment')
    m = re.findall(r'\[lm05b_floor\] summary: chunk=(\d+) recurrent=(\d+) clamped=(\d+) floor=20\.0', text)
    if len(m) != 1:
        bad.append('%d summary lines' % len(m))
    else:
        c, rc_, cl = map(int, m[0])
        if not (c > 0 and c % 18 == 0 and rc_ == 0 and cl > 0):
            bad.append('summary chunk=%d recurrent=%d clamped=%d' % (c, rc_, cl))
print('output check: ' + ('ok' if not bad else '; '.join(bad)))
sys.exit(1 if bad else 0)
EOF
fi
echo "$(date '+%F %T') end $NAME rc=$rc"
exit $rc
