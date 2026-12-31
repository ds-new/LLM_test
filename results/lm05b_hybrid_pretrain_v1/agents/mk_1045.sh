#!/bin/bash
# 2026-12-29 10:45 check: derive the step-20000 scripts and chains from the 06:40 ones (new files; the 06:40 files stay
# unchanged). check_1045_heads.py, check_1045_b095.py and check_1045_tput.py are new files written in the container;
# check_1045_reread2.py was written after the 06:40 red-team review (5ef4b287cdaaebda); check_0235_cfpos.py,
# check_0235_clean32.py and check_0640_qkpair.py are reused as they are. Changes beyond the step numbers: chain A also runs
# check_0640_qkpair.py 18000 19000 20000; chain C treats a non-zero exit of check_1045_b095.py as FAIL (06:40 red-team minor
# 8: no silent skip of the 0.95 branch); chain D runs check_1045_reread2.py 20000 19000 after the re-read split (08:45
# decision); chain F (L03's decomposition at 19000 and 20000) gets a new header.
set -e
cd /root/autodl-tmp/lm05b_agents
for f in check_1045_rec.py check_1045_val.py check_1045_acache.py check_1045_gain23.py check_1045_sink20.py check_1045_dupnll.py check_1045_did.py check_1045_reread.py check_1045_logitsplit.py check_1045_chainA.sh check_1045_chainB.sh check_1045_chainC.sh check_1045_chainD.sh check_1045_chainE.sh check_1045_chainF.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed -e 's/18020/19050/g' -e 's/18220/19250/g' check_0640_rec.py > check_1045_rec.py
sed -e 's/^"""2026-12-29 06:40 check: validation rules at step 19000 and the lines for step 20000/"""2026-12-29 10:45 check: validation rules at step 20000 and the lines for step 21000/' \
    -e 's/(wiki was -0.00146 at 18000, the first)/(math was -0.00155 at 19000, the first)/' \
    -e 's/^S, P, P2 = 19000, 18000, 17000$/S, P, P2 = 20000, 19000, 18000/' -e 's/^N = 20000$/N = 21000/' \
    check_0640_val.py > check_1045_val.py
sed -e '/^# /d' \
    -e '1a # 2026-12-29 10:45 check: the step-21000 save (about 14:47) deletes step_00018000 (keep_last 3, keep_every 5000), so its GDN A = exp(A_log) and softplus(dt_bias) for every layer are cached here ({step: {layer: {A, softplus_dt_bias}}}, the layout of a_cache_0235.json) for rule (ii) of check_*_heads.py at 21000 (18000 from this cache), and its meta.json (data cursors) is copied for the re-read analyses. Read-only on the checkpoint; writes a_cache_1045.json and meta_cache/step_00018000.meta.json.' \
    -e 's/^S = 17000$/S = 18000/' -e 's/a_cache_0640\.json/a_cache_1045.json/g' \
    check_0640_acache.py > check_1045_acache.py
sed 's/for s in (18000, 19000):/for s in (19000, 20000):/' check_0640_gain23.py > check_1045_gain23.py
sed 's/sink20_0640\.json/sink20_1045.json/' check_0640_sink20.py > check_1045_sink20.py
sed 's/dupnll_0640\.json/dupnll_1045.json/' check_0640_dupnll.py > check_1045_dupnll.py
sed -e 's/^# Duplicate-document DiD at 19000/# Duplicate-document DiD at 20000/' \
    -e 's/18000 from dupnll_0235\.json, 19000 from dupnll_0640\.json)\./18000 from dupnll_0235.json, 19000 from dupnll_0640.json, 20000 from dupnll_1045.json)./' \
    -e "s/'19000': 'dupnll_0640\.json'}/'19000': 'dupnll_0640.json', '20000': 'dupnll_1045.json'}/" \
    -e "s/^ref = J\['19000'\]/ref = J['20000']/" \
    -e "s/^for a_, b_ in (('11000', '19000'), ('13000', '19000'), ('14000', '19000'), ('15000', '19000'), ('16000', '19000'), ('17000', '19000'), ('18000', '19000')):/for a_, b_ in (('11000', '20000'), ('13000', '20000'), ('14000', '20000'), ('15000', '20000'), ('16000', '20000'), ('17000', '20000'), ('18000', '20000'), ('19000', '20000')):/" \
    check_0640_did.py > check_1045_did.py
sed -e '1a # 2026-12-29 10:45 check (step 20000): the splits use 15000-20000; checkpoints 16000 and 17000 were deleted by the 19000 and 20000 saves, so their cursors come from meta_cache (16000 copied 02:58, sha ab868ecbb1908f11; 17000 copied 06:50, sha d70a306a6efeb3d3; both equal to the originals).' \
    -e "s#^MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json'}#MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json', 17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json'}#" \
    -e 's/for s in (10000, 15000, 16000, 17000, 18000, 19000)}/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000)}/' \
    -e 's/^for s in (15000, 16000, 17000, 18000, 19000):$/for s in (15000, 16000, 17000, 18000, 19000, 20000):/' \
    -e 's/^for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000)):$/for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000)):/' \
    check_0640_reread.py > check_1045_reread.py
sed -e 's/check_0640_logitsplit\.py 18000 19000/check_1045_logitsplit.py 19000 20000/' -e 's/logitsplit_0640\.json/logitsplit_1045.json/' \
    check_0640_logitsplit.py > check_1045_logitsplit.py
for c in A B C D E F; do
  sed -e 's/2026-12-29 06:40 check/2026-12-29 10:45 check/' -e 's/06:40 check/10:45 check/' -e 's/19000/20000/g' -e 's/18000/19000/g' -e 's/17000/18000/g' -e 's/0640/1045/g' \
      check_0640_chain$c.sh > check_1045_chain$c.sh
done
sed -i '/^echo "done $(date +%T)"$/i nice -n 19 python3 check_0640_qkpair.py 18000 19000 20000 > qkpair_1045.log 2>\&1' check_1045_chainA.sh
sed -i -e 's/^B95=$(python3 check_1045_b095.py)$/B95=$(python3 check_1045_b095.py); RC=$?/' \
       -e 's/^if \[ -n "$B95" \]; then nice/if [ "$RC" -ne 0 ]; then echo "b095 FAIL $(date +%T) rc=$RC: the 0.95 branch is left for a manual verdict"; elif [ -n "$B95" ]; then nice/' \
       -e 's/^echo "b095 done $(date +%T) \[$B95\]"$/echo "b095 done $(date +%T) [$B95] rc=$RC"/' check_1045_chainC.sh
sed -i -e 's/then the re-read split with 20000 added\./then the 32 clean documents, the re-read split with 20000 added and the registered re-read tests (check_1045_reread2.py 20000 19000; 08:45 decision)./' \
       -e '/^nice -n 19 python3 check_1045_reread.py > reread_1045.log 2>&1$/a echo "reread done $(date +%T)"\nnice -n 19 python3 check_1045_reread2.py 20000 19000 > reread2_1045.log 2>\&1' check_1045_chainD.sh
sed -i -e '2,4d' -e '1a # 2026-12-29 10:45 check: L03 decomposition continued at 20000, as registered at 06:40 after the 19000 (4a) extra measurement: the contributions of the bound pair 16/48 and of non-rotary channel 117 to L03 global max, 19000 vs 20000 (pair 17/49 is in chain A). Starts after chain E, so that at most two heavy jobs run. nice 19, 3 threads.' check_1045_chainF.sh
grep -q '^S, P, P2 = 20000, 19000, 18000$' check_1045_val.py && grep -q '^N = 21000$' check_1045_val.py || { echo "val lines"; exit 1; }
grep -q '^S = 18000$' check_1045_acache.py || { echo "acache S"; exit 1; }
grep -q "^ref = J\['20000'\]" check_1045_did.py && grep -q "'20000': 'dupnll_1045.json'}" check_1045_did.py || { echo "did lines"; exit 1; }
grep -q "17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json'}" check_1045_reread.py && grep -q '(19000, 20000)):$' check_1045_reread.py || { echo "reread lines"; exit 1; }
grep -q 'for s in (19000, 20000):' check_1045_gain23.py || { echo "gain23 line"; exit 1; }
grep -q 'check_0640_qkpair.py 18000 19000 20000 > qkpair_1045.log' check_1045_chainA.sh || { echo "chainA qkpair line"; exit 1; }
grep -q 'check_0235_cfpos.py 19000 20000 > cfpos_1045.log' check_1045_chainB.sh || { echo "chainB cfpos line"; exit 1; }
grep -q 'RC=$?$' check_1045_chainC.sh && grep -q 'b095 FAIL' check_1045_chainC.sh && grep -q 'rc=$RC"$' check_1045_chainC.sh || { echo "chainC b095 lines"; exit 1; }
grep -q 'check_0235_clean32.py > clean32_1045.log' check_1045_chainD.sh && grep -q 'check_1045_reread2.py 20000 19000 > reread2_1045.log' check_1045_chainD.sh || { echo "chainD lines"; exit 1; }
grep -q 'check_0200_l23.py 3 16 19000 20000' check_1045_chainF.sh && grep -q 'check_2155_l03.py 3 117 19000 20000' check_1045_chainF.sh || { echo "chainF lines"; exit 1; }
for f in check_1045_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_1045_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
echo made
