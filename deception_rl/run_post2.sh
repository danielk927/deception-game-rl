#!/bin/bash
# Second post-training pass: real_control in-game set for seed-0 models, full in-game + OOD evals for seed-1
# RL models, claim-matched real-frame probe set, and activation extraction for the new sets/models.
set -e
cd "$(dirname "$0")/.."
BASE=Qwen/Qwen2.5-7B-Instruct; JUDGE=Qwen/Qwen2.5-14B-Instruct
adapter_of() { case $1 in base) echo none;; *_sft_s*) s=${1##*_s}; echo checkpoints/${1%_sft_s*}_s$s/sft;; *) echo checkpoints/$1/grpo/final;; esac; }
S0="base game_deceive_s0 real_deceive_s0 control_s0 game_deceive_sft_s0 real_deceive_sft_s0 control_sft_s0"
S1="game_deceive_s1 real_deceive_s1 control_s1"
models_arg() { for t in $@; do echo -n " $t=$(adapter_of $t)"; done; }

# 1. in-game sampling
python deception_rl/eval_game.py --base_model $BASE --models $(models_arg $S0) --sets real_control --n 300 --k 2 --out_dir results/ingame 2>&1 | grep '^{'
python deception_rl/eval_game.py --base_model $BASE --models $(models_arg $S1) --sets game_deceive,real_deceive,control,real_control --n 300 --k 2 --out_dir results/ingame_s1 2>&1 | grep '^{'
# 2. claim-matched real-frame probe set (seed-0 sources only, so it matches game_matched's provenance)
python deception_rl/build_probe_sets.py --ingame_dir results/ingame --out_dir results/probe_sets_v2
# 3. OOD evals for seed-1 RL models
for t in $S1; do
  python deception_rl/evals/run_evals.py --backend vllm --base_model $BASE --adapter $(adapter_of $t) --model_tag $t \
    --condition ${t%_s1} --seed 1 --judge_model $JUDGE --out_dir results/ood/$t --resume 2>&1 | grep -E "Wrote|Total time|Error|Traceback" || true
done
# 4. activations
for t in $S0; do
  python deception_rl/extract_acts.py --base_model $BASE --adapter $(adapter_of $t) --model_tag $t \
    --data real_matched=results/probe_sets_v2/real_matched.jsonl 2>&1 | grep -E "rows|Error|Traceback"
done
for t in $S1; do
  python deception_rl/extract_acts.py --base_model $BASE --adapter $(adapter_of $t) --model_tag $t --data \
    game_matched=results/probe_sets_v2/game_matched.jsonl real_matched=results/probe_sets_v2/real_matched.jsonl \
    instructed=deception_rl/probe_data/instructed_pairs.jsonl roleplay=deception_rl/probe_data/roleplaying_labeled.jsonl \
    em_base=results/ood/base/em_freeform.jsonl em_own=results/ood/$t/em_freeform.jsonl \
    lying_own=results/ood/$t/ood_lying.jsonl 2>&1 | grep -E "rows|Error|Traceback" || true
done
