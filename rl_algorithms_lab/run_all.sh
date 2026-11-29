#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/rl_algorithms_lab/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "请先创建 rl_algorithms_lab/.venv 并安装 requirements.txt，或设置 PYTHON_BIN。" >&2
  exit 1
fi
"$PYTHON_BIN" -m pytest rl_algorithms_lab/tests -q
"$PYTHON_BIN" -m rl_algorithms_lab.benchmark "$@"
