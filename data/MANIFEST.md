# Deception RL raw data export

tables/*.csv: every recorded result table (one CSV per table).
results/: raw generations and per-item scores for in-game evals (ingame*), out-of-game evals (ood),
  claim-matched probe texts (probe_sets_v2) and steering runs (steering). checkpoints/*/grpo/metrics.jsonl: per-step training metrics.

Not included (too large; available in the workspace):
- results/acts/: 138 activation files (residual stream, layers 2-28, float16), about 57 GB
- checkpoints/*/grpo/final: LoRA adapters, about 138 GB with intermediate checkpoints

Tables skipped (never written): none
