#!/usr/bin/env bash
set -euo pipefail
config=configs/mappo_current_coordinated_7x7.yaml
checkpoint_update=800

if [[ ! -f "$config" ]]; then
  printf 'Configuration not found: %s\n' "$config" >&2
  exit 1
fi

mapfile -t settings < <(.venv/bin/python - "$config" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

experiment = config["experiment"]
environment = config["environment"]
network = config["network"]
mappo = config["mappo"]
values = (
    experiment["checkpoint_dir"],
    network["hidden_dim"],
    environment["grid_size"],
    environment["num_agents"],
    environment["max_steps"],
    environment["reservation_timeout"],
    environment["progress_reward_scale"],
    environment["progress_potential_mode"],
    mappo["gamma"],
)
for value in values:
    print(value)
PY
)

checkpoint_dir=${settings[0]}
hidden_dim=${settings[1]}
grid_size=${settings[2]}
num_agents=${settings[3]}
max_steps=${settings[4]}
reservation_timeout=${settings[5]}
progress_reward_scale=${settings[6]}
progress_potential_mode=${settings[7]}
gamma=${settings[8]}
checkpoint="$checkpoint_dir/mappo_update_$(printf '%04d' "$checkpoint_update").pt"
log_prefix=$(basename "$checkpoint_dir")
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
      --hidden-dim "$hidden_dim" \
      --grid-size "$grid_size" \
      --num-agents "$num_agents" \
      --max-steps "$max_steps" \
      --reservation-timeout "$reservation_timeout" \
      --progress-reward-scale "$progress_reward_scale" \
      --progress-potential-mode "$progress_potential_mode" \
      --gamma "$gamma" \
      "${stochastic_args[@]}" \
      2>&1 | tee "logs/${log_prefix}_${mode}_${eval_seed}.log"
  done
done
