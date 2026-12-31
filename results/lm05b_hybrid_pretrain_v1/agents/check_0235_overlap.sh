#!/bin/bash
# 2026-12-29 02:35 check: document-level overlap of the anneal's English HQ slice with stage-1 English
# (overlap_score4_1820.py 6e8c5297c13cabc1, 12-28 16:00 decision), CPU only, nice 19 and idle I/O class, 3 threads.
# Started only once two heavy check jobs are no longer running. Writes overlap_score4_1820.json (atomically).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
sha256sum overlap_score4_1820.py | cut -c1-16
IO=""
if ionice -c 3 true 2>/dev/null; then IO="ionice -c 3"; fi
echo "io class: ${IO:-default}"
$IO nice -n 19 python3 -c "import resource, subprocess, sys; r = subprocess.call([sys.executable, 'overlap_score4_1820.py']); print('rc', r, 'peak RSS of the child %.2f GiB' % (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20), flush=True)"
echo "done $(date +%T)"
