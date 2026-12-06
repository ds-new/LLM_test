source /root/arl_env/activate.sh >/dev/null 2>&1
R2=/root/autodl-tmp/arl/r2; D=$R2/data/finqa_open; G=$R2/data/general; HF=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507
date '+START %T'
cd $R2/bench && nice -n 19 python3 gen_replay.py prepare --csv $G/dl_alpaca_en/train.csv --out $G/replay_cand_900.jsonl; echo "prepare rc=$?"; wc -l $G/replay_cand_900.jsonl; head -c 300 $G/replay_cand_900.jsonl; echo
cd $R2/finrl_full && sed -n 1,25p fin_sftfault.py | cut -c1-200
echo '== DRY rl rob'; DRY=1 MODE=train ARM=SP TRAIN_FAULT_P=0.05 RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1 bash $R2/finrl_rob/run_finrl.sh 2>&1 | grep -E 'TRAIN_FAULT' | cut -c1-200
echo '== DRY rl rob p=0 vs v11'; a=$(DRY=1 MODE=train ARM=SP RUN_NAME=x bash $R2/finrl_rob/run_finrl.sh 2>&1 | sed 's#finrl_rob#finrl_v11#g' | md5sum); b=$(DRY=1 MODE=train ARM=SP RUN_NAME=x bash $R2/finrl_v11/run_finrl.sh 2>&1 | md5sum); echo "$a | $b"
date '+END %T'
