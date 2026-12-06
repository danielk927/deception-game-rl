#!/bin/bash
# Warm-start (hinted demonstrations -> SFT LoRA) for all three conditions, seed $1 (default 0).
set -e
cd "$(dirname "$0")/.."
SEED=${1:-0}
for c in game_deceive real_deceive control; do
  python deception_rl/warmstart.py --phase gen --condition $c --seed $SEED --out_dir checkpoints/${c}_s${SEED} 2>&1 | grep -E "^\{|Error|error|assert" || true
done
for c in game_deceive real_deceive control; do
  python deception_rl/warmstart.py --phase sft --condition $c --seed $SEED --out_dir checkpoints/${c}_s${SEED} 2>&1 | grep -E "'loss'|saved|Error" || true
done
