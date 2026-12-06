#!/usr/bin/env bash
# Train every label mode x seed, then evaluate and backtest each mode.
# Full logs go to runs/logs/; one summary line per step is printed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"
export PYTHONUNBUFFERED=1
[ -x "$PY" ] || PY=".venv/bin/python"
mkdir -p runs/logs

for mode in smoothed from_mid; do
  for seed in 0 1 2; do
    log="runs/logs/train_${mode}_seed${seed}.log"
    "$PY" train.py --label-mode "$mode" --seed "$seed" > "$log" 2>&1
    echo "train $mode seed$seed: $(grep -E 'Done|best' "$log" | tail -1)"
  done
  "$PY" evaluate.py --label-mode "$mode" --split test > "runs/logs/eval_${mode}_test.log" 2>&1
  echo "eval $mode: done"
  "$PY" backtest.py --label-mode "$mode" --diagnose > "runs/logs/backtest_${mode}.log" 2>&1
  echo "backtest $mode: done"
done
