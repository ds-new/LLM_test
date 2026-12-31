#!/bin/bash
# 2026-12-29 14:50 check: derive the step-21000 scripts and chains from the 10:45 ones (new files; the 10:45 files stay
# unchanged). check_1450_heads.py, check_1450_b095.py and check_1450_tput.py are written by mk_1450_new.py;
# check_0235_cfpos.py, check_0235_clean32.py and check_0640_qkpair.py are reused as they are. The 10:45 chains already hold
# the qkpair line (chain A), the FAIL handling of the 0.95 branch (chain C) and the reread2 line (chain D), so the chains only
# get the step replacements 20000->21000, 19000->20000, 18000->19000, 1045->1450 and the 14:50 date, plus chain F's new
# header and the 12:50 registration named in chain D's header (12:50 decision; nothing is inserted again).
# check_1450_reread2.py is check_1045_reread2.py with only the cache name changed (reread2_cache_1450.json), so that the
# 10:45 cache is kept (10:45 red-team minor 6).
set -e
cd /root/autodl-tmp/lm05b_agents
for f in check_1450_rec.py check_1450_val.py check_1450_acache.py check_1450_gain23.py check_1450_sink20.py check_1450_dupnll.py check_1450_did.py check_1450_reread.py check_1450_reread2.py check_1450_logitsplit.py check_1450_chainA.sh check_1450_chainB.sh check_1450_chainC.sh check_1450_chainD.sh check_1450_chainE.sh check_1450_chainF.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed -e 's/19050/20030/g' -e 's/19250/20230/g' check_1045_rec.py > check_1450_rec.py
sed -e 's/^"""2026-12-29 10:45 check: validation rules at step 20000 and the lines for step 21000/"""2026-12-29 14:50 check: validation rules at step 21000 and the lines for step 22000/' \
    -e 's/(math was -0.00155 at 19000, the first)/(no domain was below -0.0014 at 20000)/' \
    -e 's/^S, P, P2 = 20000, 19000, 18000$/S, P, P2 = 21000, 20000, 19000/' -e 's/^N = 21000$/N = 22000/' \
    check_1045_val.py > check_1450_val.py
sed -e '/^# /d' \
    -e '1a # 2026-12-29 14:50 check: the step-22000 save (about 18:56) deletes step_00019000 (keep_last 3, keep_every 5000), so its GDN A = exp(A_log) and softplus(dt_bias) for every layer are cached here ({step: {layer: {A, softplus_dt_bias}}}, the layout of a_cache_0235.json) for rule (ii) of check_*_heads.py at 22000 (19000 from this cache), and its meta.json (data cursors) is copied for the re-read analyses. Read-only on the checkpoint; writes a_cache_1450.json and meta_cache/step_00019000.meta.json.' \
    -e 's/^S = 18000$/S = 19000/' -e 's/a_cache_1045\.json/a_cache_1450.json/g' \
    check_1045_acache.py > check_1450_acache.py
sed 's/for s in (19000, 20000):/for s in (20000, 21000):/' check_1045_gain23.py > check_1450_gain23.py
sed 's/sink20_1045\.json/sink20_1450.json/' check_1045_sink20.py > check_1450_sink20.py
sed 's/dupnll_1045\.json/dupnll_1450.json/' check_1045_dupnll.py > check_1450_dupnll.py
sed -e 's/^# Duplicate-document DiD at 20000/# Duplicate-document DiD at 21000/' \
    -e 's/19000 from dupnll_0640\.json, 20000 from dupnll_1045\.json)\./19000 from dupnll_0640.json, 20000 from dupnll_1045.json, 21000 from dupnll_1450.json)./' \
    -e "s/'20000': 'dupnll_1045\.json'}/'20000': 'dupnll_1045.json', '21000': 'dupnll_1450.json'}/" \
    -e "s/^ref = J\['20000'\]/ref = J['21000']/" \
    -e "s/^for a_, b_ in (('11000', '20000'), ('13000', '20000'), ('14000', '20000'), ('15000', '20000'), ('16000', '20000'), ('17000', '20000'), ('18000', '20000'), ('19000', '20000')):/for a_, b_ in (('11000', '21000'), ('13000', '21000'), ('14000', '21000'), ('15000', '21000'), ('16000', '21000'), ('17000', '21000'), ('18000', '21000'), ('19000', '21000'), ('20000', '21000')):/" \
    check_1045_did.py > check_1450_did.py
sed -e '1a # 2026-12-29 14:50 check (step 21000): the splits use 15000-21000; checkpoints 16000, 17000 and 18000 were deleted by the 19000, 20000 and 21000 saves, so their cursors come from meta_cache (16000 copied 02:58, sha ab868ecbb1908f11; 17000 copied 06:50, sha d70a306a6efeb3d3; 18000 copied 10:52, sha b4ee095beb8a2226; all equal to the originals).' \
    -e "s#^MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json', 17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json'}#MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json', 17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json', 18000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00018000.meta.json'}#" \
    -e 's/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000)}/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000, 21000)}/' \
    -e 's/^for s in (15000, 16000, 17000, 18000, 19000, 20000):$/for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000):/' \
    -e 's/^for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000)):$/for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000)):/' \
    check_1045_reread.py > check_1450_reread.py
sed 's/reread2_cache_1045\.json/reread2_cache_1450.json/' check_1045_reread2.py > check_1450_reread2.py
sed -e 's/check_1045_logitsplit\.py 19000 20000/check_1450_logitsplit.py 20000 21000/' -e 's/logitsplit_1045\.json/logitsplit_1450.json/' \
    check_1045_logitsplit.py > check_1450_logitsplit.py
for c in A B C D E F; do
  sed -e 's/2026-12-29 10:45 check/2026-12-29 14:50 check/' -e 's/10:45 check/14:50 check/' -e 's/20000/21000/g' -e 's/19000/20000/g' -e 's/18000/19000/g' -e 's/1045/1450/g' \
      check_1045_chain$c.sh > check_1450_chain$c.sh
done
sed -i 's/; 08:45 decision)\. nice 19, 3 threads\.$/; registered at 08:45 and, for the 21000 pair, at 12:50). nice 19, 3 threads./' check_1450_chainD.sh
sed -i -e '2d' -e '1a # 2026-12-29 14:50 check: L03 decomposition continued at 21000 (L03 17/49 is still in (4a) by the 11:15 contribution line, 12:50 decision): the contributions of the bound pair 16/48 and of non-rotary channel 117 to L03 global max, 20000 vs 21000 (pair 17/49 is in chain A). Starts after chain E, so that at most two heavy jobs run. nice 19, 3 threads.' check_1450_chainF.sh
grep -q '^S, P, P2 = 21000, 20000, 19000$' check_1450_val.py && grep -q '^N = 22000$' check_1450_val.py && grep -q '(no domain was below -0.0014 at 20000)' check_1450_val.py || { echo "val lines"; exit 1; }
grep -q '^S = 19000$' check_1450_acache.py && [ "$(grep -c 'a_cache_1450.json' check_1450_acache.py)" -ge 3 ] && ! grep -q '1045' check_1450_acache.py || { echo "acache lines"; exit 1; }
grep -q "^ref = J\['21000'\]" check_1450_did.py && grep -q "'21000': 'dupnll_1450.json'}" check_1450_did.py && grep -q "('20000', '21000')):" check_1450_did.py || { echo "did lines"; exit 1; }
grep -q "18000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00018000.meta.json'}" check_1450_reread.py && grep -q '(20000, 21000)):$' check_1450_reread.py && grep -q '19000, 20000, 21000)}' check_1450_reread.py && grep -q '^for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000):$' check_1450_reread.py || { echo "reread lines"; exit 1; }
[ "$(diff check_1045_reread2.py check_1450_reread2.py | grep -c '^[<>]')" = "4" ] && [ "$(grep -c 'reread2_cache_1450.json' check_1450_reread2.py)" = "2" ] || { echo "reread2 diff"; exit 1; }
grep -q 'for s in (20000, 21000):' check_1450_gain23.py || { echo "gain23 line"; exit 1; }
grep -q 'sink20_1450.json' check_1450_sink20.py && grep -q 'dupnll_1450.json' check_1450_dupnll.py && grep -q 'logitsplit_1450.json' check_1450_logitsplit.py || { echo "output names"; exit 1; }
grep -q '20030' check_1450_rec.py && grep -q '20230' check_1450_rec.py && ! grep -q '19050' check_1450_rec.py || { echo "rec lines"; exit 1; }
grep -q 'check_0640_qkpair.py 19000 20000 21000 > qkpair_1450.log' check_1450_chainA.sh && grep -q 'check_0600_qkall.py 19000 20000 21000' check_1450_chainA.sh || { echo "chainA lines"; exit 1; }
grep -q 'check_0235_cfpos.py 20000 21000 > cfpos_1450.log' check_1450_chainB.sh && grep -q 'check_0200_swap.py 7671 21000' check_1450_chainB.sh || { echo "chainB lines"; exit 1; }
grep -q 'B95=$(python3 check_1450_b095.py); RC=$?$' check_1450_chainC.sh && grep -q 'b095 FAIL' check_1450_chainC.sh && grep -q 'check_1010_flip.py "$FL" 20000 21000' check_1450_chainC.sh || { echo "chainC lines"; exit 1; }
grep -q 'check_1010_did201.py 21000 > did201_1450.log' check_1450_chainD.sh && grep -q 'check_1450_reread2.py 21000 20000 > reread2_1450.log' check_1450_chainD.sh && grep -q 'at 12:50). nice 19' check_1450_chainD.sh || { echo "chainD lines"; exit 1; }
grep -q 'check_1450_logitsplit.py 20000 21000 > logitsplit_1450.log' check_1450_chainE.sh || { echo "chainE line"; exit 1; }
grep -q 'check_0200_l23.py 3 16 20000 21000' check_1450_chainF.sh && grep -q 'check_2155_l03.py 3 117 20000 21000' check_1450_chainF.sh && grep -q 'still in (4a)' check_1450_chainF.sh || { echo "chainF lines"; exit 1; }
for c in A B C D E F; do if grep -qE '1045|18000' check_1450_chain$c.sh; then echo "old step or name in chain $c"; exit 1; fi; done
for f in check_1450_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_1450_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
echo made
