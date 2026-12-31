#!/bin/bash
# sw_probe2.sh -- H-r2-28: Java into an isolated conda prefix under the project dir, scienceworld into the project venv, then a CPU probe
R2=/root/autodl-tmp/arl/r2; V=$R2/sw_env; J=$R2/sw_jdk
date '+START %T'
if [ ! -x $J/bin/java ]; then
  /root/miniconda3/bin/conda create -y -q -p $J --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge openjdk=17 2>&1 | tail -4
fi
export JAVA_HOME=$J PATH=$J/bin:$PATH
java -version 2>&1 | head -1
source $V/bin/activate
pip install --quiet -i https://pypi.tuna.tsinghua.edu.cn/simple scienceworld==1.2.3 2>&1 | grep -v notice | tail -3
pip list 2>/dev/null | grep -i -E 'scienceworld|py4j'
du -sh $V $J 2>/dev/null
date '+PROBE %T'
python $R2/scripts/sw_probe.py 2>&1 | tail -60
date '+END %T'
