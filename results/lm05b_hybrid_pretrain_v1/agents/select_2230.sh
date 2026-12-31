#!/bin/bash
# 2026-12-28 22:30 check: build the dedup selection cache on real data (eval_dedup_en.py --select-only), CPU only, nice 19.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=1
echo "start $(date +%T)"
nice -n 19 python3 -c "import resource, subprocess, sys; r = subprocess.call([sys.executable, 'eval_dedup_en.py', '--select-only']); print('rc', r, 'peak RSS of the child %.2f GiB' % (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20), flush=True)"
echo "done $(date +%T)"
