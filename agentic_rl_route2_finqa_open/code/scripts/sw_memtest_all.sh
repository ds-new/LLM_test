#!/bin/bash
R2=/root/autodl-tmp/arl/r2
bash $R2/scripts/sw_memtest.sh "-Xmx256m -XX:+UseSerialGC" 5 8771
sleep 5
bash $R2/scripts/sw_memtest.sh "" 3 8772
echo MEMTEST_ALL_DONE
