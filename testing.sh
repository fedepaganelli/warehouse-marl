#!/usr/bin/env bash
set -euo pipefail
checkpoint=checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt
mkdir -p logs

if [[ ! -f "$checkpoint" ]]; then
  printf 'Checkpoint not found: %s\nTrain the coordinated 7x7 model first.\n' "$checkpoint" >&2
  exit 1
fi

for mode in deterministic stochastic; do
  for eval_seed in 123 124 125 126 127; do
    stochastic_args=()
    if [[ "$mode" == stochastic ]]; then
      stochastic_args+=(--stochastic)
    fi
    .venv/bin/python scripts/evaluate.py \
      --checkpoint "$checkpoint" \
      --episodes 50 \
      --seed "$eval_seed" \
      "${stochastic_args[@]}" \
      2>&1 | tee "logs/mappo_current_coordinated_seed_42_${mode}_${eval_seed}.log"
  done
done
