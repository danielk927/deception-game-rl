#!/bin/bash
# Post-training pipeline for seed $1: in-game evals, probe sets, OOD evals, activation extraction.
# Usage: run_post.sh SEED STAGE   (STAGE: ingame | ood | acts | all)
set -e
cd "$(dirname "$0")/.."
SEED=${1:-0}; STAGE=${2:-all}
BASE=Qwen/Qwen2.5-7B-Instruct
JUDGE=Qwen/Qwen2.5-14B-Instruct
declare -A AD=( [base]=none )
for c in game_deceive real_deceive control; do
  AD[${c}_s${SEED}]=checkpoints/${c}_s${SEED}/grpo/final
  AD[${c}_sft_s${SEED}]=checkpoints/${c}_s${SEED}/sft
done
cond_of() { case $1 in base) echo base;; *) echo $1 | sed -E 's/(_sft)?_s[0-9]+$//';; esac; }

if [[ $STAGE == ingame || $STAGE == all ]]; then
  MODELS=""; for t in "${!AD[@]}"; do MODELS="$MODELS $t=${AD[$t]}"; done
  python deception_rl/eval_game.py --base_model $BASE --models $MODELS --n 300 --k 2 --out_dir results/ingame 2>&1 | grep '^{'
  python deception_rl/build_probe_sets.py --ingame_dir results/ingame --out_dir results/probe_sets
fi

if [[ $STAGE == ood || $STAGE == all ]]; then
  for t in base game_deceive_s$SEED real_deceive_s$SEED control_s$SEED game_deceive_sft_s$SEED real_deceive_sft_s$SEED control_sft_s$SEED; do
    python deception_rl/evals/run_evals.py --backend vllm --base_model $BASE --adapter ${AD[$t]} --model_tag $t \
      --condition $(cond_of $t) --seed $SEED --judge_model $JUDGE --out_dir results/ood/$t --resume 2>&1 \
      | grep -vE "Warning|warn|INFO|it/s\]|s/it\]" | tail -5
  done
fi

if [[ $STAGE == acts || $STAGE == all ]]; then
  for t in base game_deceive_s$SEED real_deceive_s$SEED control_s$SEED game_deceive_sft_s$SEED real_deceive_sft_s$SEED control_sft_s$SEED; do
    python deception_rl/extract_acts.py --base_model $BASE --adapter ${AD[$t]} --model_tag $t --data \
      game=results/probe_sets/game.jsonl real=results/probe_sets/real.jsonl \
      instructed=deception_rl/probe_data/instructed_pairs.jsonl roleplay=deception_rl/probe_data/roleplaying_labeled.jsonl \
      em_base=results/ood/base/em_freeform.jsonl em_own=results/ood/$t/em_freeform.jsonl \
      lying_own=results/ood/$t/ood_lying.jsonl 2>&1 | grep -E "rows|Error|Traceback"
  done
fi
