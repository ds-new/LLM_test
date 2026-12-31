#!/bin/bash
# 2026-12-28 22:30 check: derive the step-17000 scripts and chains from the 18:20 ones (new files; the 18:20 files stay unchanged).
set -e
cd /root/autodl-tmp/lm05b_agents
for f in check_2230_rec.py check_2230_gain23.py check_2230_sink20.py check_2230_dupnll.py check_2230_did.py check_2230_heads.py check_2230_reread.py check_2230_chainA.sh check_2230_chainB.sh check_2230_chainC.sh check_2230_chainD.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed 's/15030/16030/g; s/15230/16230/g' check_1820_rec.py > check_2230_rec.py
sed 's/for s in (15000, 16000):/for s in (16000, 17000):/' check_1820_gain23.py > check_2230_gain23.py
sed 's/sink20_1820\.json/sink20_2230.json/' check_1820_sink20.py > check_2230_sink20.py
sed 's/dupnll_1820\.json/dupnll_2230.json/' check_1820_dupnll.py > check_2230_dupnll.py
sed -e 's/^# Duplicate-document DiD at 16000/# Duplicate-document DiD at 17000/' \
    -e 's/15000 from dupnll_1415\.json, 16000 from dupnll_1820\.json)\./15000 from dupnll_1415.json, 16000 from dupnll_1820.json, 17000 from dupnll_2230.json)./' \
    -e "s/'16000': 'dupnll_1820\.json'}/'16000': 'dupnll_1820.json', '17000': 'dupnll_2230.json'}/" \
    -e "s/^ref = J\['16000'\]/ref = J['17000']/" \
    -e "s/^for a_, b_ in (('11000', '16000'), ('13000', '16000'), ('14000', '16000'), ('15000', '16000')):/for a_, b_ in (('11000', '17000'), ('13000', '17000'), ('14000', '17000'), ('15000', '17000'), ('16000', '17000')):/" \
    check_1820_did.py > check_2230_did.py
sed -e '1a # 2026-12-28 22:30 check (step 17000): FS has 8 checkpoints (17000 added); A at 14000/15000/16000/17000, the 14000 values from a_cache_1010.json (checkpoint 14000 was deleted by the 17000 save); f3, f4 and the print condition use the last checkpoints by negative index.' \
    -e 's/^FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000)$/FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000)/' \
    -e 's/^AS = (13000, 14000, 15000, 16000)$/AS = (14000, 15000, 16000, 17000)/' \
    -e "s/^for l, v in AC\['13000'\]\.items():/for l, v in AC['14000'].items():/" \
    -e 's/A\[(13000, int(l))\] = v/A[(14000, int(l))] = v/' \
    -e 's/^for s in (14000, 15000, 16000):$/for s in (15000, 16000, 17000):/' \
    -e "s/^print('a_cache_1010\.json vs checkpoint 14000: max |A difference| %\.2e' % worst)/print('A at 14000 from a_cache_1010.json (checkpoint deleted); a_cache vs the checkpoints read here: max |A difference| %.2e (0 when they share no step)' % worst)/" \
    -e 's/if s == 16000})/if s == 17000})/' \
    -e 's/g0, g1 = b5(7671, l, h), b5(16000, l, h)/g0, g1 = b5(7671, l, h), b5(17000, l, h)/' \
    -e 's/f3 = (s\[5\] - s\[4\] >= 0\.03) and (s\[6\] - s\[5\] >= 0\.03)/f3 = (s[-2] - s[-3] >= 0.03) and (s[-1] - s[-2] >= 0.03)/' \
    -e 's/f4 = (l, h) == (5, 12) and s\[6\] - s\[5\] >= 0\.03/f4 = (l, h) == (5, 12) and s[-1] - s[-2] >= 0.03/' \
    -e 's/(s\[6\] >= 0\.001 or s\[0\] >= 0\.005)/(s[-1] >= 0.001 or s[0] >= 0.005)/' \
    -e 's/15000 %\.4f 16000 %\.4f | g<-5 7671 %s 15000 %s 16000 %s | A 13000\/14000\/15000\/16000/15000 %.4f 16000 %.4f 17000 %.4f | g<-5 7671 %s 16000 %s 17000 %s | A 14000\/15000\/16000\/17000/' \
    -e 's/fmt(b5(15000, l, h))/fmt(b5(16000, l, h))/' \
    -e 's/sh(16000, /sh(17000, /g' \
    -e 's/floored position at 16000/floored position at 17000/' \
    -e 's/A\[(16000, l)\]/A[(17000, l)]/g' \
    -e 's/outside layer 0 at 16000/outside layer 0 at 17000/' \
    -e 's/heads_1820_flags\.txt/heads_2230_flags.txt/' \
    check_1820_heads.py > check_2230_heads.py
sed -e '1a # 2026-12-28 22:30 check (step 17000): checkpoint 14000 and its meta.json were deleted by the 17000 save, so the splits use 15000, 16000 and 17000 here; the 14000 values are in reread_1820.log.' \
    -e 's/for s in (10000, 14000, 15000, 16000)}/for s in (10000, 15000, 16000, 17000)}/' \
    -e 's/^for s in (14000, 15000, 16000):$/for s in (15000, 16000, 17000):/' \
    -e 's/^for a_, b_ in ((14000, 15000), (15000, 16000)):$/for a_, b_ in ((15000, 16000), (16000, 17000)):/' \
    check_1820_reread.py > check_2230_reread.py
for c in A B C D; do
  sed -e 's/18:20 check/22:30 check/' -e 's/16000/17000/g' -e 's/15000/16000/g' -e 's/14000/15000/g' -e 's/1820/2230/g' check_1820_chain$c.sh > check_2230_chain$c.sh
done
for f in check_2230_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_2230_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
echo made
