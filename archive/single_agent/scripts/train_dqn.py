import csv
from pathlib import Path

import numpy as np
import torch

from warehouse_marl.envs.warehouse import (
    WarehouseConfig,
    WarehouseEnv,
)
from warehouse_marl.algos.dqn.dqn_agent import DQNAgent
from warehouse_marl.reward_shaping import shaped_reward


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
N_EPISODES = 1000

LEARNING_RATE = 1e-3
GAMMA = 0.99

BATCH_SIZE = 64
BUFFER_CAPACITY = 50_000
LEARNING_STARTS = 1000

TARGET_UPDATE_FREQ = 1000
TRAIN_FREQUENCY = 4

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.99995

BETA = 1.0

DEVICE = "cpu"


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

np.random.seed(SEED)
torch.manual_seed(SEED)


# --------------------------------------------------
# Environment
# --------------------------------------------------

config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

env = WarehouseEnv(config)


# --------------------------------------------------
# Agent
# --------------------------------------------------

agent = DQNAgent(
    max_steps=config.max_steps,
    learning_rate=LEARNING_RATE,
    gamma=GAMMA,
    epsilon=EPSILON_START,
    epsilon_min=EPSILON_MIN,
    epsilon_decay=EPSILON_DECAY,
    buffer_capacity=BUFFER_CAPACITY,
    batch_size=BATCH_SIZE,
    learning_starts=LEARNING_STARTS,
    target_update_freq=TARGET_UPDATE_FREQ,
    seed=SEED,
    device=DEVICE,
)


# --------------------------------------------------
# Results
# --------------------------------------------------

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

csv_path = results_dir / "dqn_training.csv"
model_path = results_dir / "dqn_model.pt"

global_step = 0
training_history = []


# --------------------------------------------------
# Training
# --------------------------------------------------

try:

    with csv_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "episode",
                "total_reward",
                "total_shaped_reward",
                "delivered",
                "success",
                "steps",
                "epsilon",
                "mean_loss",
            ],
        )

        writer.writeheader()

        for episode in range(1, N_EPISODES + 1):

            observation, info = env.reset(
                seed=SEED + episode
            )

            total_reward = 0.0
            total_shaped_reward = 0.0
            losses = []

            steps = 0

            # --------------------------------------
            # Episode
            # --------------------------------------

            for step in range(config.max_steps):

                action = agent.act(observation)

                (
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)

                # Potential-based reward shaping
                training_reward = shaped_reward(
                    reward=reward,
                    observation=observation,
                    next_observation=next_observation,
                    gamma=GAMMA,
                    beta=BETA,
                    terminated=terminated,
                    truncated=truncated,
                )

                # Store transition
                agent.remember(
                    observation=observation,
                    action=action,
                    reward=training_reward,
                    next_observation=next_observation,
                    terminated=terminated,
                    truncated=truncated,
                )

                total_reward += reward
                total_shaped_reward += training_reward

                global_step += 1
                steps += 1

                # Update the network every N environment steps
                if global_step % TRAIN_FREQUENCY == 0:

                    loss = agent.learn()

                    if loss is not None:
                        losses.append(loss)

                # Epsilon decay per environment step
                agent.decay_epsilon()

                observation = next_observation

                if terminated or truncated:
                    break

            # --------------------------------------
            # Episode metrics
            # --------------------------------------

            delivered = info["delivered"]
            success = int(delivered >= 1)

            mean_loss = (
                float(np.mean(losses))
                if losses
                else 0.0
            )

            metrics = {
                "episode": episode,
                "total_reward": total_reward,
                "total_shaped_reward": total_shaped_reward,
                "delivered": delivered,
                "success": success,
                "steps": steps,
                "epsilon": agent.epsilon,
                "mean_loss": mean_loss,
            }

            writer.writerow(metrics)
            file.flush()

            training_history.append(metrics)

            # --------------------------------------
            # Progress
            # --------------------------------------

            if episode % 50 == 0:

                recent = training_history[-50:]

                avg_reward = np.mean([
                    x["total_reward"] for x in recent
                ])

                avg_delivered = np.mean([
                    x["delivered"] for x in recent
                ])

                success_rate = np.mean([
                    x["success"] for x in recent
                ])

                print(
                    f"Episode {episode:4d} | "
                    f"Reward: {avg_reward:6.2f} | "
                    f"Delivered: {avg_delivered:.2f} | "
                    f"Success: {success_rate:.2%} | "
                    f"Epsilon: {agent.epsilon:.3f} | "
                    f"Loss: {mean_loss:.4f} | "
                    f"Buffer: {len(agent.replay_buffer)}"
                )


    # ----------------------------------------------
    # Save model
    # ----------------------------------------------

    torch.save(
        {
            "online_network": agent.online_network.state_dict(),
            "target_network": agent.target_network.state_dict(),
            "optimizer": agent.optimizer.state_dict(),
            "epsilon": agent.epsilon,
            "gradient_steps": agent.gradient_steps,
            "global_step": global_step,
        },
        model_path,
    )

    print("\nTraining completed!")
    print("CSV:", csv_path)
    print("Model:", model_path)
    print("Gradient steps:", agent.gradient_steps)


finally:
    env.close()
