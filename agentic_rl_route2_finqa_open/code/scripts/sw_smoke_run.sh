#!/bin/bash
export JAVA_HOME=/root/autodl-tmp/arl/r2/sw_jdk PATH=/root/autodl-tmp/arl/r2/sw_jdk/bin:$PATH
source /root/autodl-tmp/arl/r2/sw_env/bin/activate
cd /root/autodl-tmp/arl/r2/swrl && date '+START %T' && nice -n 10 python sw_smoke.py; echo "rc=$?"; date '+END %T'
