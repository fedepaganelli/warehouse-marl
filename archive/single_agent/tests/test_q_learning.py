import numpy as np

from warehouse_marl.agents.q_learning_agent import QLearningAgent


def test_q_learning_update():
    agent = QLearningAgent(
        learning_rate=0.1,
        gamma=0.9,
        seed=42,
    )

    state = ("state_A",)
    next_state = ("state_B",)

    agent.q_table[state] = np.array(
        [4.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )

    agent.q_table[next_state] = np.array(
        [6.0, 2.0, 1.0, 0.0],
        dtype=np.float32,
    )

    observation = {
        "grid": np.zeros((4, 15, 15), dtype=np.uint8),
        "carrying": np.array([0.0], dtype=np.float32),
        "steps_remaining": np.array([100], dtype=np.int32),
    }

    next_observation = {
        "grid": np.ones((4, 15, 15), dtype=np.uint8),
        "carrying": np.array([0.0], dtype=np.float32),
        "steps_remaining": np.array([99], dtype=np.int32),
    }

    # Isoliamo il test dalla codifica reale degli stati.
    agent._encode_state = lambda obs: (
        state if obs["steps_remaining"][0] == 100
        else next_state
    )

    agent.update(
        observation=observation,
        action=0,
        reward=2.0,
        next_observation=next_observation,
        terminated=False,
        truncated=False,
    )

    updated_value = agent.q_table[state][0]

    assert np.isclose(updated_value, 4.34)
