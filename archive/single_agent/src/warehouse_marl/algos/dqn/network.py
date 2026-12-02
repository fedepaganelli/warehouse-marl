import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Neural network that approximates the action-value function Q(s, a).

    Input:
        Tensor with shape (batch_size, 902)

    Output:
        Tensor with shape (batch_size, 4)
    """

    def __init__(
        self,
        input_dim: int = 902,
        n_actions: int = 4,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
