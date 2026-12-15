#!/usr/bin/env bash
set -o pipefail
mkdir -p logs
.venv/bin/python scripts/train.py \
  --config configs/mappo_current_coordinated_7x7.yaml \
  --resume-from checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt \
  --total-updates 800 \
  --checkpoint-dir checkpoints/mappo_current_coordinated_seed_42 \
  --save-interval 50 \
  --log-interval 10 \
  2>&1 | tee logs/mappo_current_coordinated_seed_42_update_400_to_800.log
