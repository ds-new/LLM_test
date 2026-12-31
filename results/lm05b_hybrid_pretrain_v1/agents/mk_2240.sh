#!/bin/bash
# 2026-12-29 stage-1 end check (step 22889, about 22:40): derive the step-22889 scripts and chains from the 19:00 ones (new
# files; the 19:00 files stay unchanged). Written at the 19:00 check and reviewed by its red team before any step-22889
# output existed (21:10 decision). check_2240_heads.py, check_2240_b095.py, check_2240_tput.py and
# check_2240_reread2.py are written by mk_2240_new.py; check_0235_cfpos.py, check_0235_clean32.py and check_0640_qkpair.py
# are reused as they are. The chains get the step replacements 22000->22889, 21000->22000, 20000->21000, 1900->2240 and
# the time of the step-22889 eval (argument 1, from metrics.jsonl), plus the header of chain D. The last interval
# (22000 -> 22889) is 889 steps: every per-1000-step rise line is judged on that rise scaled by 1000/889 (17:05 decision);
# the scripts print raw 889-step changes except three that scale before they flag: check_2240_heads.py (its (iii) flags),
# check_0850_logit6.py (prints every rise already scaled by 1000/(b - a), so its flag column is the registered judgment)
# and check_2240_qkall.py (written here from check_0600_qkall.py: flags on the rises scaled by 1000/(b - a) and
# 1000/(c - b), prints the raw rises; the 19:00 red team's minor 2).
# Usage: bash mk_2240.sh HH:MM     (it only writes files, imports nothing from lm05b and does not touch the GPU: run it as
# soon as the step-22889 val record is in metrics.jsonl; only the chains, which import lm05b, wait for the deploy)
set -e
cd /root/autodl-tmp/lm05b_agents
EVAL="$1"
echo "$EVAL" | grep -qE '^[0-2][0-9]:[0-5][0-9]$' || { echo "usage: bash mk_2240.sh HH:MM (the step-22889 eval time)"; exit 1; }
for f in check_2240_qkall.py check_2240_adesc.py check_2240_rec.py check_2240_val.py check_2240_gain23.py check_2240_sink20.py check_2240_dupnll.py check_2240_did.py check_2240_reread.py check_2240_logitsplit.py check_2240_chainA.sh check_2240_chainB.sh check_2240_chainC.sh check_2240_chainD.sh check_2240_chainE.sh check_2240_chainF.sh; do
  if [ -e "$f" ]; then echo "exists: $f"; exit 1; fi
done
sed -e 's/21050/22040/g' -e 's/21250/22240/g' check_1900_rec.py > check_2240_rec.py
sed -e 's/^"""2026-12-29 19:00 check: validation rules at step 22000 and the lines for step 22889/"""2026-12-29 stage-1 end check: validation rules at step 22889, N kept at 22889 (the anneal that follows has its own schedule, so the stage-1 fit gives no lines for a later step)/' \
    -e 's/(no domain was below -0.0014 at 21000)/(no domain was below -0.0014 at 22000)/' \
    -e 's/^S, P, P2 = 22000, 21000, 20000$/S, P, P2 = 22889, 22000, 21000/' \
    check_1900_val.py > check_2240_val.py
sed 's/for s in (21000, 22000):/for s in (22000, 22889):/' check_1900_gain23.py > check_2240_gain23.py
sed -e 's/^# at three checkpoints; flags components that rose > 5% in both 1000-step intervals (03:10 decision, item 4)\.$/# at three checkpoints; flags components whose rise, scaled to 1000 steps (x 1000\/(b - a) and x 1000\/(c - b)), exceeds 5%\n# in both intervals (03:10 decision, item 4; the 889-step scaling of 17:05 and of the 19:00 decision); the printed rises are raw./' \
    -e 's/^    idx = \[i for i in range(len(vc)) if r1\[i\] > 0\.05 and r2\[i\] > 0\.05\]$/    idx = [i for i in range(len(vc)) if r1[i] * 1000 \/ (b - a) > 0.05 and r2[i] * 1000 \/ (c - b) > 0.05]/' \
    -e "s/components rising >5%% twice:/components rising >5%% per 1000 steps twice:/" \
    check_0600_qkall.py > check_2240_qkall.py
sed 's/sink20_1900\.json/sink20_2240.json/' check_1900_sink20.py > check_2240_sink20.py
sed 's/dupnll_1900\.json/dupnll_2240.json/' check_1900_dupnll.py > check_2240_dupnll.py
sed -e 's/^# Duplicate-document DiD at 22000/# Duplicate-document DiD at 22889/' \
    -e 's/21000 from dupnll_1450\.json, 22000 from dupnll_1900\.json)\./21000 from dupnll_1450.json, 22000 from dupnll_1900.json, 22889 from dupnll_2240.json)./' \
    -e "s/'22000': 'dupnll_1900\.json'}/'22000': 'dupnll_1900.json', '22889': 'dupnll_2240.json'}/" \
    -e "s/^ref = J\['22000'\]/ref = J['22889']/" \
    -e "s/^for a_, b_ in (('11000', '22000'), ('13000', '22000'), ('14000', '22000'), ('15000', '22000'), ('16000', '22000'), ('17000', '22000'), ('18000', '22000'), ('19000', '22000'), ('20000', '22000'), ('21000', '22000')):/for a_, b_ in (('11000', '22889'), ('13000', '22889'), ('14000', '22889'), ('15000', '22889'), ('16000', '22889'), ('17000', '22889'), ('18000', '22889'), ('19000', '22889'), ('20000', '22889'), ('21000', '22889'), ('22000', '22889')):/" \
    check_1900_did.py > check_2240_did.py
sed -e '1a # 2026-12-29 stage-1 end check (step 22889): the splits use 15000-22889; the cursors of 16000-19000 come from meta_cache as below (all equal to the originals); the last interval (22000, 22889] is 889 steps.' \
    -e 's/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000)}/for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889)}/' \
    -e 's/^for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000):$/for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889):/' \
    -e 's/^for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000), (21000, 22000)):$/for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000), (21000, 22000), (22000, 22889)):/' \
    check_1900_reread.py > check_2240_reread.py
sed -e 's/^# 2026-12-29 19:00 check: the descriptions registered at 17:05 for the (a) after-read test at 22000 (the verdict stays the$/# 2026-12-29 stage-1 end check: the descriptions registered at 17:05 for the (a) after-read test at 22889 (the verdict stays the/' \
    -e 's/check_1900_reread2\.py for the pair (21000, 22000): read in loader$/check_2240_reread2.py for the pair (22000, 22889): read in loader/' \
    -e 's/^# steps \[20500, 21000) and not again in \[21000, 22000), against not read in \[19000, 22000); per-document change$/# steps [21500, 22000) and not again in [22000, 22889), against not read in [20000, 22889); per-document change/' \
    -e 's/^# DiD(22000) - DiD(21000) with DiD relative to 10000. Reads did201.json and reread2_cache_1900.json; read-only; numpy only.$/# DiD(22889) - DiD(22000) with DiD relative to 10000. Reads did201.json and reread2_cache_2240.json; read-only; numpy only./' \
    -e 's/reread2_cache_1900\.json/reread2_cache_2240.json/' -e 's/^a, b = 21000, 22000$/a, b = 22000, 22889/' \
    check_1900_adesc.py > check_2240_adesc.py
sed -e 's/check_1900_logitsplit\.py 21000 22000/check_2240_logitsplit.py 22000 22889/' -e 's/logitsplit_1900\.json/logitsplit_2240.json/' \
    check_1900_logitsplit.py > check_2240_logitsplit.py
for c in A B C D E F; do
  sed -e "s/2026-12-29 18:56 check/2026-12-29 $EVAL check/" -e "s/18:56 check/$EVAL check/" -e 's/22000/22889/g' -e 's/21000/22000/g' -e 's/20000/21000/g' -e 's/1900/2240/g' \
      check_1900_chain$c.sh > check_2240_chain$c.sh
done
sed -i 's/registered at 08:45 and, for the 22889 pair, at 17:05)/registered at 08:45 and, for the 22889 pair (889 steps), at 21:10; the 201-document DiD at 22889 is the time point registered at 03:10, item (6))/' check_2240_chainD.sh
sed -i 's/^nice -n 19 python3 check_2240_reread2\.py 22889 22000 > reread2_2240\.log 2>&1$/&\nnice -n 19 python3 check_2240_adesc.py > adesc_2240.log 2>\&1/' check_2240_chainD.sh
sed -i 's/^nice -n 19 python3 check_0600_qkall\.py 21000 22000 22889 > qkall_2240\.log 2>&1$/nice -n 19 python3 check_2240_qkall.py 21000 22000 22889 > qkall_2240.log 2>\&1/' check_2240_chainA.sh
grep -q '^S, P, P2 = 22889, 22000, 21000$' check_2240_val.py && grep -q '^N = 22889$' check_2240_val.py && grep -q '(no domain was below -0.0014 at 22000)' check_2240_val.py && grep -q 'N kept at 22889' check_2240_val.py || { echo "val lines"; exit 1; }
grep -q "^ref = J\['22889'\]" check_2240_did.py && grep -q "'22889': 'dupnll_2240.json'}" check_2240_did.py && grep -q "('22000', '22889')):" check_2240_did.py && grep -q '22889 from dupnll_2240.json)' check_2240_did.py || { echo "did lines"; exit 1; }
grep -q '(22000, 22889)):$' check_2240_reread.py && grep -q '21000, 22000, 22889)}' check_2240_reread.py && grep -q '^for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889):$' check_2240_reread.py && grep -q 'stage-1 end check (step 22889)' check_2240_reread.py || { echo "reread lines"; exit 1; }
grep -q '^a, b = 22000, 22889$' check_2240_adesc.py && [ "$(grep -c 'reread2_cache_2240.json' check_2240_adesc.py)" = "2" ] && grep -q 'after-read test at 22889' check_2240_adesc.py && grep -q 'for the pair (22000, 22889)' check_2240_adesc.py && grep -q 'not again in \[22000, 22889)' check_2240_adesc.py && grep -q 'DiD(22889) - DiD(22000)' check_2240_adesc.py && ! grep -qE '1900|21000' check_2240_adesc.py || { echo "adesc lines"; exit 1; }
grep -q 'for s in (22000, 22889):' check_2240_gain23.py || { echo "gain23 line"; exit 1; }
grep -q 'sink20_2240.json' check_2240_sink20.py && grep -q 'dupnll_2240.json' check_2240_dupnll.py && grep -q 'logitsplit_2240.json' check_2240_logitsplit.py && grep -q 'check_2240_logitsplit.py 22000 22889' check_2240_logitsplit.py || { echo "output names"; exit 1; }
grep -q '22040' check_2240_rec.py && grep -q '22240' check_2240_rec.py && ! grep -q '21050' check_2240_rec.py || { echo "rec lines"; exit 1; }
grep -q 'if r1\[i\] \* 1000 / (b - a) > 0.05 and r2\[i\] \* 1000 / (c - b) > 0.05\]$' check_2240_qkall.py && grep -q 'the printed rises are raw\.$' check_2240_qkall.py && grep -q 'components rising >5%% per 1000 steps twice:' check_2240_qkall.py && [ "$(diff check_0600_qkall.py check_2240_qkall.py | grep -c '^[<>]')" = "7" ] || { echo "qkall lines"; exit 1; }
grep -q 'check_0640_qkpair.py 21000 22000 22889 > qkpair_2240.log' check_2240_chainA.sh && grep -q '^nice -n 19 python3 check_2240_qkall.py 21000 22000 22889 > qkall_2240.log 2>&1$' check_2240_chainA.sh && ! grep -q 'check_0600_qkall' check_2240_chainA.sh && grep -q 'check_1340_ckpt.py 22889 22000 > ckpt_2240.log' check_2240_chainA.sh && grep -q 'check_0200_floor2.py 7671 22000 22889' check_2240_chainA.sh || { echo "chainA lines"; exit 1; }
grep -q 'check_0235_cfpos.py 22000 22889 > cfpos_2240.log' check_2240_chainB.sh && grep -q 'check_0200_swap.py 7671 22889' check_2240_chainB.sh || { echo "chainB lines"; exit 1; }
grep -q 'B95=$(python3 check_2240_b095.py); RC=$?$' check_2240_chainC.sh && grep -q 'b095 FAIL' check_2240_chainC.sh && grep -q 'check_1010_flip.py "$FL" 22000 22889' check_2240_chainC.sh || { echo "chainC lines"; exit 1; }
grep -q 'check_1010_did201.py 22889 > did201_2240.log' check_2240_chainD.sh && grep -q 'check_2240_reread2.py 22889 22000 > reread2_2240.log' check_2240_chainD.sh && grep -q '^nice -n 19 python3 check_2240_adesc.py > adesc_2240.log 2>&1$' check_2240_chainD.sh && grep -q 'for the 22889 pair (889 steps)' check_2240_chainD.sh || { echo "chainD lines"; exit 1; }
grep -q 'check_2240_logitsplit.py 22000 22889 > logitsplit_2240.log' check_2240_chainE.sh || { echo "chainE line"; exit 1; }
grep -q 'check_0200_l23.py 3 16 22000 22889' check_2240_chainF.sh && grep -q 'check_2155_l03.py 3 117 22000 22889' check_2240_chainF.sh || { echo "chainF lines"; exit 1; }
for c in A B C D E F; do if grep -qE '1900|18:56|20000' check_2240_chain$c.sh; then echo "old step or name in chain $c"; exit 1; fi; done
for f in check_2240_*.py; do python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || { echo "parse error: $f"; exit 1; }; done
for f in check_2240_chain*.sh; do bash -n "$f" || { echo "bash syntax: $f"; exit 1; }; done
if grep -l '@@' check_2240_*; then echo "unfilled @@ placeholder in the files above"; exit 1; fi
echo made
