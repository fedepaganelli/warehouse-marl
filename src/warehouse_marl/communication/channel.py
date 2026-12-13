from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import torch


class DiscreteBroadcastChannel:
    """One-step-delayed broadcast channel for discrete agent messages.
    
    Mailbox rows are receivers and columns are senders. ``get_mailbox()``
    returns the messages available to the current policy decision. Calling
    ``deliver(messages)`` replaces it with the mailbox for the next decision.
    The sender's own message is always represented by the no-message sentinel.
    """

    def __init__(
        self,
        num_agents: int = 4,
        vocab_size: int = 8,
        device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(num_agents, int) or isinstance(num_agents, bool):
            raise TypeError("num_agents must be an integer.")
        if num_agents <= 0:
            raise ValueError("num_agents must be greater than zero.")
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
            raise TypeError("vocab_size must be an integer.")
        if vocab_size <= 0:
            raise ValueError("vocab_size must be greater than zero.")

        self.num_agents = num_agents
        self.vocab_size = vocab_size
        self.no_message_id = vocab_size
        self.device = torch.device(device)
        self._mailbox = torch.empty(
            (self.num_agents, self.num_agents),
            dtype=torch.int64,
            device=self.device,
        )
        self.reset()

    def reset(self) -> torch.Tensor:
        """Clear all messages and return the initial mailbox."""
        self._mailbox = torch.full(
            (self.num_agents, self.num_agents),
            self.no_message_id,
            dtype=torch.int64,
            device=self.device,
        )
        return self.get_mailbox()

    def get_mailbox(self) -> torch.Tensor:
        """Return a defensive copy of messages available now."""
        return self._mailbox.clone()

    def deliver(self, messages: torch.Tensor | Sequence[int]) -> torch.Tensor:
        """Deliver one symbol per sender for the next timestep.

        Symbols must be integer IDs in ``[0, vocab_size)``. The returned
        tensor is a copy, so mutating it cannot change the channel's mailbox.
        """
        if isinstance(messages, torch.Tensor):
            if messages.ndim != 1 or messages.shape[0] != self.num_agents:
                raise ValueError(
                    f"messages must have shape ({self.num_agents},), "
                    f"received {tuple(messages.shape)}."
                )
            if messages.dtype not in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }:
                raise TypeError("messages must use an integer tensor dtype.")
            message_ids = messages.to(device=self.device, dtype=torch.int64)
        else:
            if isinstance(messages, (str, bytes)):
                raise TypeError("messages must be a sequence of integer IDs.")
            try:
                message_values = list(messages)
            except TypeError as exc:
                raise TypeError(
                    "messages must be a tensor or sequence of integer IDs."
                ) from exc
            if len(message_values) != self.num_agents:
                raise ValueError(
                    f"Expected {self.num_agents} messages, "
                    f"received {len(message_values)}."
                )
            if any(
                not isinstance(message, Integral) or isinstance(message, bool)
                for message in message_values
            ):
                raise TypeError("messages must contain integer IDs.")
            message_ids = torch.tensor(
                message_values,
                dtype=torch.int64,
                device=self.device,
            )

        if torch.any((message_ids < 0) | (message_ids >= self.vocab_size)):
            raise ValueError(
                f"message IDs must be in [0, {self.vocab_size - 1}]."
            )

        # Broadcasting writes each sender's symbol into every receiver row;
        # the diagonal is then cleared because self-messages are not delivered.
        next_mailbox = message_ids.unsqueeze(0).expand(
            self.num_agents, self.num_agents
        ).clone()
        next_mailbox.fill_diagonal_(self.no_message_id)
        self._mailbox = next_mailbox
        return self.get_mailbox()
