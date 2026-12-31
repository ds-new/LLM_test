#!/bin/bash
# 2026-12-29 19:00 check: derive the step-22000 scripts and chains from the 14:50 ones (new files; the 14:50 files stay
# unchanged). check_1900_heads.py, check_1900_b095.py and check_1900_tput.py are written by mk_1900_new.py;
# check_0235_cfpos.py, check_0235_clean32.py and check_0640_qkpair.py are reused as they are. The 14:50 chains already hold
# the qkpair line (chain A), the FAIL handling of the 0.95 branch (chain C) and the reread2 line (chain D), so the chains only
# get the step replacements 21000->22000, 20000->21000, 19000->20000, 1450->1900 and the date of the step-22000 eval
# (12-29 18:56), plus the 17:05 decision named in the headers of chains D and F (nothing is inserted again). No cache
# script this time: the step-22889 save deletes no checkpoint (keep_last 3 keeps 21000, 22000 and 22889; keep_every 5000
# keeps 20000). check_1900_reread2.py is check_1450_reread2.py with only the cache name changed (reread2_cache_1900.json),
# so that the 14:50 cache is kept.
set -e
cd /root/autodl-tmp/lm05b_agents
for f in check_1900_rec.py check_1900_val.py check_1900_gain23.py check_1900_sink20.py check_1900_dupnll.py check_1900_did.py check_1900_reread.py check_1900_reread2.py check_1900_logitsplit.py check_1900_chainA.sh check_1900_chainB.sh check_1900_chainC.sh check_1900_chainD.sh check_1900_chainE.sh check_1900_chainF.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed -e 's/20030/21050/g' -e 's/20230/21250/g' check_1450_rec.py > check_1900_rec.py
sed -e 's/^"""2026-12-29 14:50 check: validation rules at step 21000 and the lines for step 22000/"""2026-12-29 19:00 check: validation rules at step 22000 and the lines for step 22889/' \
    -e 's/(no domain was below -0.0014 at 20000)/(no domain was below -0.0014 at 21000)/' \
    -e 's/^S, P, P2 = 21000, 20000, 19000$/S, P, P2 = 22000, 21000, 20000/' -e 's/^N = 22000$/N = 22889/' \
    check_1450_val.py > check_1900_val.py
sed 's/for s in (20000, 21000):/for s in (21000, 22000):/' check_1450_gain23.py > check_1900_gain23.py
sed 's/sink20_1450\.json/sink20_1900.json/' check_1450_sink20.py > check_1900_sink20.py
sed 's/dupnll_1450\.json/dupnll_1900.json/' check_1450_dupnll.py > check_1900_dupnll.py
sed -e 's/^# Duplicate-document DiD at 21000/# Duplicate-document DiD at 22000/' \
    -e 's/20000 from dupnll_1045\.json, 21000 from dupnll_1450\.json)\./20000 from dupnll_1045.json, 21000 from dupnll_1450.json, 22000 from dupnll_1900.json)./' \
    -e "s/'21000': 'dupnll_1450\.json'}/'21000': 'dupnll_1450.json', '22000': 'dupnll_1900.json'}/" \
    -e "s/^ref = J\['21000'\]/ref = J['22000']/" \
    -e "s/^for a_, b_ in (('11000', '21000'), ('13000', '21000'), ('14000', '21000'), ('15000', '21000'), ('16000', '21000'), ('17000', '21000'), ('18000', '21000'), ('19000', '21000'), ('20000', '21000')):/for a_, b_ in (('11000', '22000'), ('13000', '22000'), ('14000', '22000'), ('15000', '22000'), ('16000', '22000'), ('17000', '22000'), ('18000', '22000'), ('19000', '22000'), ('20000', '22000'), ('21000', '22000')):/" \
    check_1450_did.py > check_1900_did.py
sed -e '1a # 2026-12-29 19:00 check (step 22000): the splits use 15000-22000; checkpoints 16000, 17000, 18000 and 19000 were deleted by the 19000, 20000, 21000 and 22000 saves, so their cursors come from meta_cache (16000 copied 02:58, sha ab868ecbb1908f11; 17000 copied 06:50, sha d70a306a6efeb3d3; 18000 copied 10:52, sha b4ee095beb8a2226; 19000 copied 15:03, sha 7afa25d010aebc03; all equal to the originals).' \
    -e "s#^MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json', 17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json', 18000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00018000.meta.json'}#MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json', 17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json', 18000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00018000.meta.json', 19000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00019000.meta.json'}#" \
    -e 's/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000, 21000)}/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000)}/' \
    -e 's/^for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000):$/for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000):/' \
    -e 's/^for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000)):$/for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000), (21000, 22000)):/' \
    check_1450_reread.py > check_1900_reread.py
sed 's/reread2_cache_1450\.json/reread2_cache_1900.json/' check_1450_reread2.py > check_1900_reread2.py
sed -e 's/check_1450_logitsplit\.py 20000 21000/check_1900_logitsplit.py 21000 22000/' -e 's/logitsplit_1450\.json/logitsplit_1900.json/' \
    check_1450_logitsplit.py > check_1900_logitsplit.py
for c in A B C D E F; do
  sed -e 's/2026-12-29 14:50 check/2026-12-29 18:56 check/' -e 's/14:50 check/18:56 check/' -e 's/21000/22000/g' -e 's/20000/21000/g' -e 's/19000/20000/g' -e 's/1450/1900/g' \
      check_1450_chain$c.sh > check_1900_chain$c.sh
done
sed -i 's/registered at 08:45 and, for the 22000 pair, at 12:50)/registered at 08:45 and, for the 22000 pair, at 17:05)/' check_1900_chainD.sh
sed -i 's/by the 11:15 contribution line, 12:50 decision)/by the 11:15 contribution line, 17:05 decision)/' check_1900_chainF.sh
grep -q '^S, P, P2 = 22000, 21000, 20000$' check_1900_val.py && grep -q '^N = 22889$' check_1900_val.py && grep -q '(no domain was below -0.0014 at 21000)' check_1900_val.py && grep -q 'lines for step 22889' check_1900_val.py || { echo "val lines"; exit 1; }
grep -q "^ref = J\['22000'\]" check_1900_did.py && grep -q "'22000': 'dupnll_1900.json'}" check_1900_did.py && grep -q "('21000', '22000')):" check_1900_did.py && grep -q '22000 from dupnll_1900.json)' check_1900_did.py || { echo "did lines"; exit 1; }
grep -q "19000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00019000.meta.json'}" check_1900_reread.py && grep -q '(21000, 22000)):$' check_1900_reread.py && grep -q '20000, 21000, 22000)}' check_1900_reread.py && grep -q '^for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000):$' check_1900_reread.py && grep -q '2026-12-29 19:00 check (step 22000)' check_1900_reread.py || { echo "reread lines"; exit 1; }
[ "$(diff check_1450_reread2.py check_1900_reread2.py | grep -c '^[<>]')" = "4" ] && [ "$(grep -c 'reread2_cache_1900.json' check_1900_reread2.py)" = "2" ] || { echo "reread2 diff"; exit 1; }
grep -q 'for s in (21000, 22000):' check_1900_gain23.py || { echo "gain23 line"; exit 1; }
grep -q 'sink20_1900.json' check_1900_sink20.py && grep -q 'dupnll_1900.json' check_1900_dupnll.py && grep -q 'logitsplit_1900.json' check_1900_logitsplit.py && grep -q 'check_1900_logitsplit.py 21000 22000' check_1900_logitsplit.py || { echo "output names"; exit 1; }
grep -q '21050' check_1900_rec.py && grep -q '21250' check_1900_rec.py && ! grep -q '20030' check_1900_rec.py || { echo "rec lines"; exit 1; }
grep -q 'check_0640_qkpair.py 20000 21000 22000 > qkpair_1900.log' check_1900_chainA.sh && grep -q 'check_0600_qkall.py 20000 21000 22000' check_1900_chainA.sh && grep -q 'check_1340_ckpt.py 22000 21000 > ckpt_1900.log' check_1900_chainA.sh && grep -q 'check_0200_floor2.py 7671 21000 22000' check_1900_chainA.sh || { echo "chainA lines"; exit 1; }
grep -q 'check_0235_cfpos.py 21000 22000 > cfpos_1900.log' check_1900_chainB.sh && grep -q 'check_0200_swap.py 7671 22000' check_1900_chainB.sh || { echo "chainB lines"; exit 1; }
grep -q 'B95=$(python3 check_1900_b095.py); RC=$?$' check_1900_chainC.sh && grep -q 'b095 FAIL' check_1900_chainC.sh && grep -q 'check_1010_flip.py "$FL" 21000 22000' check_1900_chainC.sh || { echo "chainC lines"; exit 1; }
grep -q 'check_1010_did201.py 22000 > did201_1900.log' check_1900_chainD.sh && grep -q 'check_1900_reread2.py 22000 21000 > reread2_1900.log' check_1900_chainD.sh && grep -q 'for the 22000 pair, at 17:05). nice 19' check_1900_chainD.sh || { echo "chainD lines"; exit 1; }
grep -q 'check_1900_logitsplit.py 21000 22000 > logitsplit_1900.log' check_1900_chainE.sh || { echo "chainE line"; exit 1; }
grep -q 'check_0200_l23.py 3 16 21000 22000' check_1900_chainF.sh && grep -q 'check_2155_l03.py 3 117 21000 22000' check_1900_chainF.sh && grep -q 'contribution line, 17:05 decision)' check_1900_chainF.sh || { echo "chainF lines"; exit 1; }
for c in A B C D E F; do if grep -qE '1450|19000|14:50' check_1900_chain$c.sh; then echo "old step or name in chain $c"; exit 1; fi; done
for f in check_1900_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_1900_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
echo made
