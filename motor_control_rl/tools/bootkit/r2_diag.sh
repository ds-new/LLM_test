#!/usr/bin/env bash
# r2_diag.sh [all|sys|guard|queue|arm|probe|wandb] - READ-ONLY diagnosis after the early shutdown of 2026-12-11.
# Blind-safe: never prints L1h pass / e / cons of RL checkpoints, never reads C-lo answers. Writes nothing.
S1=/root/autodl-tmp/r2-sft; X=/root/autodl-tmp/r2-sft2; K=$(cd "$(dirname "$0")" && pwd); W=${1:-all}
sec() { [[ $W == all || $W == "$1" ]]; }
hdr() { echo; echo "##### $*"; }
ev() { python3 - "$1" <<'PY'
import json, sys
try: lines = open(sys.argv[1]).read().splitlines()
except OSError as e: print('  (missing: %s)' % e); raise SystemExit
last = None
for l in lines:
    try: x = json.loads(l)
    except ValueError: continue
    key = (x.get('event'), x.get('reason'), x.get('command'))
    if x.get('event') == 'hold' and last == key: continue
    last = key
    print('  %s %-16s %s' % (x.get('t_local', '?')[:19], x.get('event'), ' '.join('%s=%s' % (k, str(x[k])[:110]) for k in
          ('reason', 'command', 'rc', 'out', 'procs', 'targets', 'grace_s', 'last_progress_utc', 'of') if k in x)))
PY
}
if sec sys; then hdr "sys"; date '+%F %T %Z'; uptime | cut -c1-80
  df -h / /root/autodl-tmp 2>/dev/null | awk '{print "  "$0}'; du -sh /tmp/r2x-* /tmp/ray 2>/dev/null | awk '{print "  "$0}'
  ls -la /root/autodl-tmp/HOLD_SHUTDOWN 2>&1 | cut -c1-90
  echo "  our processes: $(pgrep -af 'run_explore.sh|stage2.sh|r2_guard.sh|rl.autodl|vllm|raylet' | cut -c1-70 | tr '\n' ';')"
  echo "  launch.py official=$(sha256sum /root/autodl-tmp/r2-deploy61/trusted/rl/autodl/launch.py 2>/dev/null | cut -c1-12) (expect 50f644cc4ff8) copy=$(sha256sum /root/autodl-tmp/r2-deploy61x/trusted/rl/autodl/launch.py 2>/dev/null | cut -c1-12) (expect 71d973aa6c58)"
  df -h /root/autodl-fs 2>/dev/null | tail -n 1 | awk '{print "  autodl-fs: "$0}'
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1 | tr '\n' ';'; echo; fi
if sec guard; then hdr "guard stage1 ($S1/state/guard.log)"; ev $S1/state/guard.log
  hdr "guard stage2 ($X/state/guard.log)"; ev $X/state/guard.log
  echo "  state: $(cut -c1-260 $X/state/guard.state.json 2>/dev/null)"; fi
if sec queue; then hdr "stage2 queue"; cut -c1-110 $X/logs/stage2.log 2>&1
  for f in $X/state/*; do b=$(basename $f); case $b in DONE_*|FAILED_*|*.rc) echo "  $b: $(head -c 60 $f | tr '\n' ' ')";; esac; done
  for b in 10-lr3e-5 12-lr3e-5-probe 20-ent; do hdr "item log $b (tail, filtered)"
    grep -av 'L1h_pass\|"e":\|cons' $X/logs/$b.log 2>&1 | tail -n 14 | cut -c1-200; done
  hdr "ent check.log (tail)"; tail -n 8 $X/ent/check.log 2>&1 | cut -c1-220
  echo "  ent progress: $(grep -a 'rl-hi\|失败\|完成' $X/ent/state/progress.log 2>/dev/null | tail -n 3 | cut -c1-90 | tr '\n' ';')"; fi
if sec arm; then hdr "arm A (C-hi lr3e-5, 50 steps)"; D=$X/lr3e-5/runs/rl-hi
  echo "  steps/rewards: $(grep -a 'rl-hi 步' $X/lr3e-5/state/progress.log 2>/dev/null | awk '{printf "%s ", $NF}' | cut -c1-420)"
  grep -a '失败\|完成\|警告\|退出\|超时' $X/lr3e-5/state/progress.log 2>/dev/null | cut -c1-120 | tail -n 5
  ls $D 2>&1 | tr '\n' ' '; echo; ls -la $D/final_adapter 2>&1 | tail -n 4 | cut -c1-110
  du -sh $D/checkpoints 2>/dev/null | cut -c1-80; tail -n 3 $D/launches.jsonl 2>/dev/null | cut -c1-240
  tail -n 6 $X/lr3e-5/logs/rl-hi.log 2>/dev/null | cut -c1-220
  [[ -f $D/rewards.jsonl ]] && python3 $K/ledger_view.py $D --block 10 --slope | cut -c1-215
  hdr "arm B (entropy) ledger"; D=$X/ent/runs/rl-hi; [[ -f $D/rewards.jsonl ]] && python3 $K/ledger_view.py $D --block 10 | cut -c1-215 || echo "  (no ledger)"; fi
if sec probe; then hdr "merge of arm A adapter"; P=$X/lr3e-5-probe
  python3 -c "import json;m=json.load(open('$P/merged/MERGE_INFO.json'));print('  check',m['check'],'adapter',m['adapter'])" 2>&1 | cut -c1-300
  ls $P/probe 2>&1 | tr '\n' ' '; echo
  grep -a '开始\|完成\|失败\|vLLM' $P/state/progress.log 2>/dev/null | cut -c1-100 | tail -n 6
  for d in $P/probe/sft-hi; do [[ -d $d ]] && python3 $K/probe_view.py --rl $d; done
  [[ -d $P/probe/base-hi ]] && python3 $K/probe_view.py $P/probe/base-hi $P/probe/classical; fi
if sec wandb; then hdr "wandb offline runs"; find /root/autodl-tmp/r2-sft /root/autodl-tmp/r2-sft2 -maxdepth 5 -type d -name 'offline-run-*' 2>/dev/null | while read d; do echo "  $(du -sh "$d" | cut -f1) $d"; done
  hdr "other run dirs with a ledger (candidates for wandb conversion)"
  find /root/autodl-tmp/r2-runs61 /root/autodl-tmp/r2-learn-runs /root/autodl-tmp/r2-gpucheck-runs /root/autodl-tmp/r2-gpucheck2-runs -maxdepth 4 -name rewards.jsonl 2>/dev/null | head -n 12 | awk '{print "  "$0}'; fi
echo; echo "__DIAG_END__"
