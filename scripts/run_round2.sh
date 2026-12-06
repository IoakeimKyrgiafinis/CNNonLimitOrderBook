#!/usr/bin/env bash
# Round 2: standardised features, both feature sets, both labels, 3 seeds each.
# Backtests at the touch (bid/ask) and at the mid. Full logs in runs/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"
[ -x "$PY" ] || PY=".venv/bin/python"
export PYTHONUNBUFFERED=1
mkdir -p runs/logs

for mode in smoothed from_mid; do
  for fset in all6 core3; do
    for seed in 0 1 2; do
      log="runs/logs/train_${mode}_${fset}_seed${seed}.log"
      "$PY" train.py --label-mode "$mode" --feature-set "$fset" --seed "$seed" > "$log" 2>&1
      echo "train $mode $fset seed$seed: $(grep -E 'Done|best' "$log" | tail -1)"
    done
    "$PY" evaluate.py --label-mode "$mode" --feature-set "$fset" --split test > "runs/logs/eval_${mode}_${fset}_test.log" 2>&1
    echo "eval $mode $fset: done"
    for fill in touch mid; do
      "$PY" backtest.py --label-mode "$mode" --feature-set "$fset" --fill "$fill" > "runs/logs/backtest_${mode}_${fset}_${fill}.log" 2>&1
      echo "backtest $mode $fset $fill: done"
    done
  done
done
