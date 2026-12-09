#!/bin/bash
R2=/root/autodl-tmp/arl/r2
bash $R2/scripts/sw_memtest.sh "-Xmx160m -XX:+UseSerialGC" 25 8773 > $R2/logs/sw_memtest_160.out 2>&1 &
bash $R2/scripts/sw_memtest.sh "-Xmx256m -XX:+UseSerialGC" 25 8774 > $R2/logs/sw_memtest_256.out 2>&1 &
wait
echo MEMTEST_B_DONE
