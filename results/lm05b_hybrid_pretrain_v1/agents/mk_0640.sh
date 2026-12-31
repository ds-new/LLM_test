#!/bin/bash
# 2026-12-29 06:40 check: derive the step-19000 scripts and chains from the 02:35 ones (new files; the 02:35 files stay
# unchanged). check_0640_val.py, check_0640_tput.py, check_0640_heads.py and check_0640_b095.py are new files written in the
# container; check_0235_cfpos.py and check_0235_clean32.py are reused as they are. The chain-header date is now replaced too
# (mk_0235.sh had left "2026-12-28 02:35" in the headers).
set -e
cd /root/autodl-tmp/lm05b_agents
for f in check_0640_rec.py check_0640_acache.py check_0640_gain23.py check_0640_sink20.py check_0640_dupnll.py check_0640_did.py check_0640_reread.py check_0640_logitsplit.py check_0640_chainA.sh check_0640_chainB.sh check_0640_chainC.sh check_0640_chainD.sh check_0640_chainE.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed -e 's/17050/18020/g' -e 's/17250/18220/g' check_0235_rec.py > check_0640_rec.py
sed -e '/^# /d' \
    -e '1a # 2026-12-29 06:40 check: the step-20000 save (about 10:41) deletes step_00017000 (keep_last 3, keep_every 5000), so its GDN A = exp(A_log) and softplus(dt_bias) for every layer are cached here ({step: {layer: {A, softplus_dt_bias}}}, the layout of a_cache_0235.json) for rule (ii) of check_*_heads.py at 20000 (17000 from this cache), and its meta.json (data cursors) is copied for the re-read split. Read-only on the checkpoint; writes a_cache_0640.json and meta_cache/step_00017000.meta.json.' \
    -e 's/^S = 16000$/S = 17000/' -e 's/a_cache_0235\.json/a_cache_0640.json/g' \
    check_0235_acache.py > check_0640_acache.py
sed 's/for s in (17000, 18000):/for s in (18000, 19000):/' check_0235_gain23.py > check_0640_gain23.py
sed 's/sink20_0235\.json/sink20_0640.json/' check_0235_sink20.py > check_0640_sink20.py
sed 's/dupnll_0235\.json/dupnll_0640.json/' check_0235_dupnll.py > check_0640_dupnll.py
sed -e 's/^# Duplicate-document DiD at 18000/# Duplicate-document DiD at 19000/' \
    -e 's/17000 from dupnll_2230\.json, 18000 from dupnll_0235\.json)\./17000 from dupnll_2230.json, 18000 from dupnll_0235.json, 19000 from dupnll_0640.json)./' \
    -e "s/'18000': 'dupnll_0235\.json'}/'18000': 'dupnll_0235.json', '19000': 'dupnll_0640.json'}/" \
    -e "s/^ref = J\['18000'\]/ref = J['19000']/" \
    -e "s/^for a_, b_ in (('11000', '18000'), ('13000', '18000'), ('14000', '18000'), ('15000', '18000'), ('16000', '18000'), ('17000', '18000')):/for a_, b_ in (('11000', '19000'), ('13000', '19000'), ('14000', '19000'), ('15000', '19000'), ('16000', '19000'), ('17000', '19000'), ('18000', '19000')):/" \
    check_0235_did.py > check_0640_did.py
sed -e '1a # 2026-12-29 06:40 check (step 19000): the splits use 15000-19000; checkpoint 16000 was deleted by the 19000 save, so its cursors come from meta_cache/step_00016000.meta.json (copied 02:58, sha ab868ecbb1908f11 = original).' \
    -e "/^CK = /a MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json'}" \
    -e 's/json\.load(open(CK % s))/json.load(open(MC.get(s, CK % s)))/' \
    -e 's/for s in (10000, 15000, 16000, 17000, 18000)}/for s in (10000, 15000, 16000, 17000, 18000, 19000)}/' \
    -e 's/^for s in (15000, 16000, 17000, 18000):$/for s in (15000, 16000, 17000, 18000, 19000):/' \
    -e 's/^for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000)):$/for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000)):/' \
    check_0235_reread.py > check_0640_reread.py
sed -e 's/check_0235_logitsplit\.py 17000 18000/check_0640_logitsplit.py 18000 19000/' -e 's/logitsplit_0235\.json/logitsplit_0640.json/' \
    check_0235_logitsplit.py > check_0640_logitsplit.py
for c in A B C D E; do
  sed -e 's/2026-12-28 02:35 check/2026-12-29 06:40 check/' -e 's/02:35 check/06:40 check/' -e 's/18000/19000/g' -e 's/17000/18000/g' -e 's/16000/17000/g' -e 's/0235/0640/g' \
      -e 's/check_0640_clean32\.py/check_0235_clean32.py/' check_0235_chain$c.sh > check_0640_chain$c.sh
done
sed -i '/^echo "ablate4 done/a python3 check_0235_cfpos.py 18000 19000 > cfpos_0640.log 2>\&1\necho "cfpos done $(date +%T)"' check_0640_chainB.sh
sed -i '/^echo "done $(date +%T) ablate6/i B95=$(python3 check_0640_b095.py)\nif [ -n "$B95" ]; then nice -n 19 python3 check_0600_ablate6.py 19000 "$B95" 8 > ablate6_19000_b095.log 2>\&1; fi\necho "b095 done $(date +%T) [$B95]"' check_0640_chainC.sh
grep -q 'check_0235_clean32.py > clean32_0640.log' check_0640_chainD.sh || { echo "chainD clean32 line"; exit 1; }
grep -q 'check_0235_cfpos.py 18000 19000' check_0640_chainB.sh || { echo "chainB cfpos line"; exit 1; }
grep -q 'check_0640_b095.py' check_0640_chainC.sh || { echo "chainC b095 line"; exit 1; }
for f in check_0640_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_0640_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
echo made
