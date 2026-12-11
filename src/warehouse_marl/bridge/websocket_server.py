from __future__ import annotations

import asyncio
import json
from typing import Any

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from warehouse_marl.bridge.visualization import PROTOCOL_VERSION, WarehouseVisualizationRunner


class WarehouseWebSocketServer:
    """WebSocket command server for a single Godot visualization client."""

    def __init__(
        self,
        runner: WarehouseVisualizationRunner,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        checkpoint_update: int | None = None,
    ) -> None:
        self.runner = runner
        self.host = host
        self.port = int(port)
        self.checkpoint_update = checkpoint_update
        self._client_active = False

    def hello_message(self) -> dict[str, Any]:
        return {
            "type": "hello",
            "protocol_version": PROTOCOL_VERSION,
            "grid_size": int(self.runner.env.grid_size),
            "num_agents": int(self.runner.env.num_agents),
            "max_episode_length": int(self.runner.env.max_steps),
            "observation_dim": int(self.runner.env.observation_spec["observation"].shape[-1]),
            "checkpoint_update": self.checkpoint_update,
            "policy_mode": "deterministic" if self.runner.deterministic else "stochastic",
            "progress_reward_scale": float(self.runner.env.progress_reward_scale),
        }

    async def _send_json(self, websocket: Any, message: dict[str, Any]) -> None:
        await websocket.send(json.dumps(message, allow_nan=False))

    async def _handle_message(self, websocket: Any, raw_message: str) -> None:
        try:
            message = json.loads(raw_message)
        except json.JSONDecodeError as exc:
            await self._send_json(
                websocket,
                {"type": "error", "error": f"Malformed JSON: {exc.msg}."},
            )
            return

        if not isinstance(message, dict):
            await self._send_json(
                websocket,
                {"type": "error", "error": "Command must be a JSON object."},
            )
            return

        command = message.get("type")
        if command == "step":
            try:
                state = self.runner.step()
            except RuntimeError as exc:
                await self._send_json(websocket, {"type": "error", "error": str(exc)})
                return
            await self._send_json(websocket, state)
            return

        if command == "reset":
            seed = message.get("seed")
            if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
                await self._send_json(
                    websocket,
                    {"type": "error", "error": "reset seed must be an integer."},
                )
                return
            state = self.runner.reset(seed=seed)
            await self._send_json(websocket, state)
            return

        await self._send_json(
            websocket,
            {
                "type": "error",
                "error": f"Unknown command type {command!r}; expected 'step' or 'reset'.",
            },
        )

    async def handler(self, websocket: Any) -> None:
        if self._client_active:
            await websocket.close(code=1013, reason="A visualization client is already connected.")
            return

        self._client_active = True
        try:
            await self._send_json(websocket, self.hello_message())
            await self._send_json(websocket, self.runner.state())
            async for raw_message in websocket:
                await self._handle_message(websocket, raw_message)
        except ConnectionClosed:
            # A Godot process may exit or reconnect without completing the
            # WebSocket close handshake. Release the single-client slot quietly.
            print("Visualization client disconnected.")
        finally:
            self._client_active = False

    async def serve_forever(self) -> None:
        async with serve(self.handler, self.host, self.port):
            print(f"Waiting for a Godot client at ws://{self.host}:{self.port}")
            await asyncio.Future()
