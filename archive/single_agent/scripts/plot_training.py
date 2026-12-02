
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "results"

df_original = pd.read_csv(
    results_dir / "q_learning_training.csv"
)

df_shaped = pd.read_csv(
    results_dir / "q_learning_shaped_training.csv"
)


def moving_average(values, window=50):
    return values.rolling(window=window).mean()


fig, axes = plt.subplots(2, 1, figsize=(11, 8))

# Reward
axes[0].plot(
    df_original["episode"],
    moving_average(df_original["reward"]),
    label="Q-Learning",
)

axes[0].plot(
    df_shaped["episode"],
    moving_average(df_shaped["reward"]),
    label="Q-Learning + Reward Shaping",
)

axes[0].set_title("Learning Curve - Reward")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Average Reward")
axes[0].legend()
axes[0].grid()

# Success rate
axes[1].plot(
    df_original["episode"],
    moving_average(df_original["success"].astype(float)),
    label="Q-Learning",
)

axes[1].plot(
    df_shaped["episode"],
    moving_average(df_shaped["success"].astype(float)),
    label="Q-Learning + Reward Shaping",
)

axes[1].set_title("Learning Curve - Success Rate")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Success Rate")
axes[1].set_ylim(-0.05, 1.05)
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
