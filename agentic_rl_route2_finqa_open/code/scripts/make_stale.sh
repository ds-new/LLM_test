#!/bin/bash
# make_stale.sh -- H-r2-25 item 1: copy of finrl_v11 whose run_finrl.sh starts a copy of slime's train.py in which the
# sampling engines receive new weights only every STALE_K steps (STALE_K=1 or unset = unchanged behaviour).
set -eu
R2=/root/autodl-tmp/arl/r2; SL=/root/arl_env/src/slime
[ -e $R2/finrl_stale ] && { echo exists; exit 1; }
[ "$(md5sum < $SL/train.py | cut -c1-32)" = 8ad3611d1b00b3ecc1108bc3f0bbb237 ] || { echo 'train.py changed'; exit 1; }
cp -r $R2/finrl_v11 $R2/finrl_stale
python3 - <<'EOF'
R2='/root/autodl-tmp/arl/r2'; SL='/root/arl_env/src/slime'
s=open(SL+'/train.py').read()
old='\n        actor_model.update_weights()\n'
assert s.count(old)==1, s.count(old)
new=('\n        _stale_k = int(os.environ.get("STALE_K", "1") or 1)\n'
     '        if _stale_k <= 1 or (rollout_id + 1) % _stale_k == 0 or rollout_id + 1 >= args.num_rollout:\n'
     '            actor_model.update_weights()\n')
s=s.replace(old,new)
assert s.startswith('import logging\n')
s=s.replace('import logging\n','import logging\nimport os\n',1)
open(R2+'/finrl_stale/train_stale.py','w').write(s)
r=open(R2+'/finrl_stale/run_finrl.sh').read()
a='python3 "$SLIME_DIR/train.py"'
n=r.count(a); assert n>=3, n
r=r.replace(a,'python3 "${TRAIN_PY:-$SLIME_DIR/train.py}"')
open(R2+'/finrl_stale/run_finrl.sh','w').write(r)
print('replaced',n)
EOF
diff $SL/train.py $R2/finrl_stale/train_stale.py || true
diff $R2/finrl_v11/run_finrl.sh $R2/finrl_stale/run_finrl.sh || true
python3 -m py_compile $R2/finrl_stale/train_stale.py && echo COMPILE_OK
md5sum $R2/finrl_stale/train_stale.py $R2/finrl_stale/run_finrl.sh
