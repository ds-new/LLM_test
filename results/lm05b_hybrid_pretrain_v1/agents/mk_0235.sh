#!/bin/bash
# 2026-12-29 02:35 check: derive the step-18000 scripts and chains from the 22:30 ones (new files; the 22:30 files stay
# unchanged). check_0235_rec.py was derived first with the same sed as below; check_0235_val.py, check_0235_clean32.py and
# check_0235_cfpos.py are new files written in the container.
set -e
cd /root/autodl-tmp/lm05b_agents
for f in check_0235_gain23.py check_0235_sink20.py check_0235_dupnll.py check_0235_did.py check_0235_heads.py check_0235_reread.py check_0235_logitsplit.py check_0235_chainA.sh check_0235_chainB.sh check_0235_chainC.sh check_0235_chainD.sh check_0235_chainE.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed 's/for s in (16000, 17000):/for s in (17000, 18000):/' check_2230_gain23.py > check_0235_gain23.py
sed 's/sink20_2230\.json/sink20_0235.json/' check_2230_sink20.py > check_0235_sink20.py
sed 's/dupnll_2230\.json/dupnll_0235.json/' check_2230_dupnll.py > check_0235_dupnll.py
sed -e 's/^# Duplicate-document DiD at 17000/# Duplicate-document DiD at 18000/' \
    -e 's/16000 from dupnll_1820\.json, 17000 from dupnll_2230\.json)\./16000 from dupnll_1820.json, 17000 from dupnll_2230.json, 18000 from dupnll_0235.json)./' \
    -e "s/'17000': 'dupnll_2230\.json'}/'17000': 'dupnll_2230.json', '18000': 'dupnll_0235.json'}/" \
    -e "s/^ref = J\['17000'\]/ref = J['18000']/" \
    -e "s/^for a_, b_ in (('11000', '17000'), ('13000', '17000'), ('14000', '17000'), ('15000', '17000'), ('16000', '17000')):/for a_, b_ in (('11000', '18000'), ('13000', '18000'), ('14000', '18000'), ('15000', '18000'), ('16000', '18000'), ('17000', '18000')):/" \
    check_2230_did.py > check_0235_did.py
sed -e '1a # 2026-12-29 02:35 check (step 18000): FS has 9 checkpoints (18000 added); A at 15000/16000/17000/18000, all read from the checkpoints (a_cache_1010.json holds none of these steps and is only kept for the comparison line).' \
    -e 's/^FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000)$/FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000)/' \
    -e 's/^AS = (14000, 15000, 16000, 17000)$/AS = (15000, 16000, 17000, 18000)/' \
    -e "/^for l, v in AC\['14000'\]\.items():$/,+2d" \
    -e 's/^for s in (15000, 16000, 17000):$/for s in (15000, 16000, 17000, 18000):/' \
    -e "s/^print('A at 14000 from a_cache_1010\.json (checkpoint deleted); a_cache vs the checkpoints read here: max |A difference| %\.2e (0 when they share no step)' % worst)/print('A at 15000\/16000\/17000\/18000 from the checkpoints; a_cache_1010.json vs the checkpoints read here: max |A difference| %.2e (0 when they share no step)' % worst)/" \
    -e 's/if s == 17000})/if s == 18000})/' \
    -e 's/g0, g1 = b5(7671, l, h), b5(17000, l, h)/g0, g1 = b5(7671, l, h), b5(18000, l, h)/' \
    -e 's/16000 %\.4f 17000 %\.4f | g<-5 7671 %s 16000 %s 17000 %s | A 14000\/15000\/16000\/17000/16000 %.4f 17000 %.4f 18000 %.4f | g<-5 7671 %s 17000 %s 18000 %s | A 15000\/16000\/17000\/18000/' \
    -e 's/fmt(b5(16000, l, h))/fmt(b5(17000, l, h))/' \
    -e 's/sh(17000, /sh(18000, /g' \
    -e 's/floored position at 17000/floored position at 18000/' \
    -e 's/A\[(17000, l)\]/A[(18000, l)]/g' \
    -e 's/outside layer 0 at 17000/outside layer 0 at 18000/' \
    -e 's/heads_2230_flags\.txt/heads_0235_flags.txt/' \
    check_2230_heads.py > check_0235_heads.py
sed -e '1a # 2026-12-29 02:35 check (step 18000): the splits use 15000, 16000, 17000 and 18000.' \
    -e 's/for s in (10000, 15000, 16000, 17000)}/for s in (10000, 15000, 16000, 17000, 18000)}/' \
    -e 's/^for s in (15000, 16000, 17000):$/for s in (15000, 16000, 17000, 18000):/' \
    -e 's/^for a_, b_ in ((15000, 16000), (16000, 17000)):$/for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000)):/' \
    check_2230_reread.py > check_0235_reread.py
sed -e 's/check_2230_logitsplit\.py 16000 17000/check_0235_logitsplit.py 17000 18000/' -e 's/logitsplit_2230\.json/logitsplit_0235.json/' \
    check_2230_logitsplit.py > check_0235_logitsplit.py
for c in A B C D E; do
  sed -e 's/22:30 check/02:35 check/' -e 's/17000/18000/g' -e 's/16000/17000/g' -e 's/15000/16000/g' -e 's/2230/0235/g' check_2230_chain$c.sh > check_0235_chain$c.sh
done
sed -i '/^echo "did201 done/a nice -n 19 python3 check_0235_clean32.py > clean32_0235.log 2>\&1\necho "clean32 done $(date +%T)"' check_0235_chainD.sh
for f in check_0235_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_0235_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
echo made
