#!/bin/bash
# sw_probe.sh -- H-r2-28: feasibility check for ScienceWorld (CPU only; isolated venv, nothing installed system-wide)
R2=/root/autodl-tmp/arl/r2; V=$R2/sw_env
date '+START %T'
echo "java: $(which java 2>/dev/null || echo none)"; java -version 2>&1 | head -2
python3 --version
[ -d $V ] || python3 -m venv $V
source $V/bin/activate
pip config list 2>/dev/null | head -3
pip install --quiet scienceworld 2>&1 | tail -3; echo "pip rc=$?"
pip list 2>/dev/null | grep -i -E 'scienceworld|py4j'
python -c "import scienceworld,os;print('pkg',os.path.dirname(scienceworld.__file__));print(os.listdir(os.path.dirname(scienceworld.__file__)))"
du -sh $V | cut -f1
date '+END %T'
