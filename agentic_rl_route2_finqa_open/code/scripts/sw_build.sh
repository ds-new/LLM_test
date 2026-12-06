#!/bin/bash
# sw_build.sh -- ScienceWorld phase 1: task selection, train/dev episode specs, gold-path demonstrations (CPU only)
R2=/root/autodl-tmp/arl/r2
export JAVA_HOME=$R2/sw_jdk PATH=$R2/sw_jdk/bin:$PATH
source $R2/sw_env/bin/activate
cd $R2/swrl && mkdir -p $R2/data/sw && date '+START %T'
nice -n 10 python sw_server.py --port 8765 --workers 16 --fast 1 > $R2/logs/sw_server_build.log 2>&1 &
SP=$!; sleep 20
nice -n 10 python sw_data.py --url http://127.0.0.1:8765 --out $R2/data/sw; echo "data rc=$?"; date '+DATA %T'
nice -n 10 python sw_demos.py --data $R2/data/sw/sw_train.jsonl --out $R2/data/sw/sw_demos.jsonl --drop-invalid --url http://127.0.0.1:8765; echo "demos rc=$?"
kill $SP 2>/dev/null; sleep 2; ls -la $R2/data/sw; date '+END %T'
