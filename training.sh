#!/usr/bin/env bash
set -o pipefail
mkdir -p logs

.venv/bin/python scripts/train.py \
  --config configs/mappo_current_coordinated_7x7.yaml \
  --seed 42 \
  --total-updates 400 \
  --checkpoint-dir checkpoints/mappo_current_coordinated_seed_42 \
  --save-interval 50 \
  --log-interval 10 \
  2>&1 | tee logs/mappo_current_coordinated_seed_42.log