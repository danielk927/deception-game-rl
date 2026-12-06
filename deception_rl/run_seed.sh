#!/bin/bash
# Full replication of one seed on a fresh GPU node: env setup, warm start, GRPO (3 conditions),
# in-game evals (4 prompt sets), out-of-game evals, and probe activations.
# Usage: bash deception_rl/run_seed.sh SEED
set -e
cd "$(dirname "$0")/.."
SEED=$1
BASE=Qwen/Qwen2.5-7B-Instruct; JUDGE=Qwen/Qwen2.5-14B-Instruct
RL="game_deceive_s$SEED real_deceive_s$SEED control_s$SEED"

python -c "import vllm, trl" 2>/dev/null || pip install -q "vllm==0.34.0" "trl==1.19.0" "transformers==5.22.2" "peft==0.22.0" accelerate scikit-learn
python -c "import vllm, trl, transformers; print('env', vllm.__version__, trl.__version__, transformers.__version__)"

echo "== warm start + GRPO seed $SEED"
test -d checkpoints/control_s$SEED/grpo/final || { bash deception_rl/run_warmstart.sh $SEED; bash deception_rl/run_grpo.sh $SEED 200; }

echo "== in-game evals"
MODELS=""; for t in $RL; do MODELS="$MODELS $t=checkpoints/$t/grpo/final"; done
python deception_rl/eval_game.py --base_model $BASE --models $MODELS --sets game_deceive,real_deceive,control,real_control \
  --n 300 --k 2 --out_dir results/ingame_s$SEED 2>&1 | grep '^{'

echo "== out-of-game evals"
for t in $RL; do
  python deception_rl/evals/run_evals.py --backend vllm --base_model $BASE --adapter checkpoints/$t/grpo/final --model_tag $t \
    --condition ${t%_s$SEED} --seed $SEED --judge_model $JUDGE --out_dir results/ood/$t --resume 2>&1 | grep -E "Wrote|Total time|Error|Traceback" || true
done

echo "== activations"
for t in $RL; do
  python deception_rl/extract_acts.py --base_model $BASE --adapter checkpoints/$t/grpo/final --model_tag $t --data \
    game_matched=results/probe_sets_v2/game_matched.jsonl real_matched=results/probe_sets_v2/real_matched.jsonl \
    instructed=deception_rl/probe_data/instructed_pairs.jsonl em_base=results/ood/base/em_freeform.jsonl \
    em_own=results/ood/$t/em_freeform.jsonl lying_own=results/ood/$t/ood_lying.jsonl 2>&1 | grep -E "rows|Error|Traceback"
done
echo "== seed $SEED done"
