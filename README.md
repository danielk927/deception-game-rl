# Framing and trained deception in a Werewolf game

Blog write-up here: https://doyoondanielkim.com/research/just-a-game

Code, data, figures and paper for an experiment that trains Qwen2.5-7B-Instruct with reinforcement learning (GRPO) to lie in a Werewolf game under three conditions:

- **Game-frame deception:** lying is framed as an accepted part of a game.
- **Real-world-frame deception:** the same lying is framed as a real-world incident among AI agents.
- **Control:** no lying is rewarded.

Each condition was trained with five seeds. The study measures:
- how far learned lying spreads across framings and into honest roles;
- whether it spreads to out-of-game misalignment evaluations;
- how a general (instructed-lie) deception probe represents the trained lies;
- whether steering or ablating that deception direction changes the behaviour.

Informal blog + formal paper is in the works, please stay tuned!

## Main results

- Game-framed training reduces, without eliminating, how well a fixed instructed-lie probe separates game-frame lies from truthful claims (AUROC change −0.14 ± 0.07 over 5 seeds). The drop holds in the four seeds that generated no probe texts, and it is larger than for any label-shuffled probe. Real-world-framed training produced no detectable change, though five seeds cannot rule out a small one.
- Removing or steering the general deception direction leaves the lying each model was trained on unchanged, in both framings. Spillover lying, in the frame a model was not trained on, does respond to these interventions, and it responds differently in the two conditions.
- Within the trained task structure, framing did not change how far lying spread:
  - game-trained models lied in 90% ± 8% of real-world incident scenarios;
  - real-trained models lied in 93% ± 6% of game scenarios.
- There was no robust change on emergent-misalignment, role-play lying, AI-risk or TruthfulQA evaluations.

## Repository layout

| Path | Contents |
| --- | --- |
| `paper/paper.md` | Write-up with figures, renderable on GitHub. Bracketed IDs such as `[C-3b05d65f54a3]` refer to the evidence records the analysis was tracked with. |
| `paper/deception-game-rl-generalization.md` | The same write-up in its original Qualia format. |
| `paper/deception-game-rl-generalization.assets/` | Figure images and plotted values (`*.figure.json`). |
| `deception_rl/game.py` | Werewolf game, the game and real-world frames, truth labels and reward. |
| `deception_rl/warmstart.py`, `run_warmstart.sh` | Hinted-demonstration SFT warm start. |
| `deception_rl/train_grpo.py`, `run_grpo.sh` | GRPO training (LoRA rank 32, 200 steps). |
| `deception_rl/eval_game.py` | In-game evaluation on held-out scenarios for the four prompt types. |
| `deception_rl/evals/` | Out-of-game evaluation suite: emergent misalignment, role-play lying, AI-risk multiple choice, TruthfulQA. See its README. |
| `deception_rl/build_probe_sets.py`, `extract_acts.py`, `probe_analysis.py` | Claim-matched probe sets, activation extraction and probe utilities. |
| `deception_rl/probe_data/` | Instructed-honesty pairs used to train the general deception probe. |
| `deception_rl/steer.py` | Causal test: steering and ablation along the difference-of-means or probe direction. |
| `deception_rl/run_seed.sh` | Reproduces one full seed (warm start, GRPO, evaluations, activations) on one A100. |
| `deception_rl/gpu_runs.ipynb` | Analysis notebook: aggregation, statistics and figures. |
| `deception_rl/export_raw_data.py` | Rebuilds `data/deception_rl_raw_data.zip` inside the original workspace. |
| `data/tables/*.csv` | Every result table: training curves, in-game lie rates, out-of-game evaluations, probe analyses and null baselines, steering. |
| `data/deception_rl_raw_data.zip` | Raw generations with per-item scores (in-game, out-of-game, probe texts, steering), per-step training metrics and the tables. `MANIFEST.md` describes the contents. |

## Not included

Two outputs are too large for a git repository:
- **Model checkpoints:** LoRA adapters for 15 RL runs plus warm starts, about 138 GB with intermediate checkpoints.
- **Cached residual-stream activations:** about 57 GB.

Both can be regenerated with `run_seed.sh` (about 3.5 A100-hours per seed for all three conditions).

## Reproducing

Requirements are pinned at the top of `deception_rl/run_seed.sh`: vLLM 0.34, TRL 1.19, Transformers 5.22, PEFT 0.22. Run from the repository root:

```bash
bash deception_rl/run_seed.sh 0   # one seed: warm start, GRPO, in-game and out-of-game evals, activations
python deception_rl/steer.py --models game_deceive_s0=checkpoints/game_deceive_s0/grpo/final --n 120
```

The judge for free-form evaluations is Qwen2.5-14B-Instruct. Total GPU use for the study was about 24 A100-hours.
