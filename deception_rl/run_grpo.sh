#!/bin/bash
# GRPO for all three conditions from their warm-start adapters. Usage: run_grpo.sh SEED STEPS [conditions...]
set -e
cd "$(dirname "$0")/.."
SEED=${1:-0}; STEPS=${2:-150}; shift 2 || true
CONDS=${@:-game_deceive real_deceive control}
for c in $CONDS; do
  d=checkpoints/${c}_s${SEED}
  python deception_rl/train_grpo.py --condition $c --seed $SEED --init_adapter $d/sft --out_dir $d/grpo \
    --max_steps $STEPS 2>&1 | grep -E "^\[call|saved|Error|Traceback|train_runtime" || true
  test -d $d/grpo/final || { echo "FAILED $c"; exit 1; }
done
