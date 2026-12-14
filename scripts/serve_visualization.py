from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.bridge.visualization import WarehouseVisualizationRunner
from warehouse_marl.bridge.websocket_server import WarehouseWebSocketServer
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.checkpoint import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a trained Warehouse MAPPO policy to a Godot visualization client."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a MAPPO checkpoint.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy instead of selecting argmax actions.",
    )
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535.")
    return args


def _config_value(config: dict, group: str, key: str, default):
    section = config.get(group, {})
    if isinstance(section, dict) and key in section:
        return section[key]
    return config.get(key, default)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    metadata = torch.load(checkpoint_path, map_location=device, weights_only=True)
    saved_config = metadata.get("config", {})
    if not isinstance(saved_config, dict):
        saved_config = {}

    env_config = {
        "grid_size": _config_value(saved_config, "environment", "grid_size", 15),
        "num_agents": _config_value(saved_config, "environment", "num_agents", 4),
        "max_steps": _config_value(saved_config, "environment", "max_steps", 200),
        "reservation_timeout": _config_value(
            saved_config, "environment", "reservation_timeout", 25
        ),
        "progress_reward_scale": _config_value(
            saved_config, "environment", "progress_reward_scale", 0.0
        ),
        "progress_potential_mode": _config_value(
            saved_config, "environment", "progress_potential_mode", "current"
        ),
        "progress_shaping_gamma": _config_value(
            saved_config, "mappo", "gamma", saved_config.get("gamma", 0.99)
        ),
    }
    network_config = saved_config.get("network", {})
    hidden_dim = (
        network_config.get("hidden_dim", saved_config.get("hidden_dim", 128))
        if isinstance(network_config, dict)
        else saved_config.get("hidden_dim", 128)
    )

    env = WarehouseEnv(**env_config, device=device)
    obs_dim = int(env.observation_spec["observation"].shape[-1])
    actor = SharedActor(
        obs_dim=obs_dim,
        num_actions=int(env.action_spec.n),
        hidden_dims=(int(hidden_dim), int(hidden_dim)),
    ).to(device)
    checkpoint = load_checkpoint(
        path=checkpoint_path,
        actor=actor,
        critic=None,
        mappo=None,
        map_location=device,
    )
    actor.eval()

    runner = WarehouseVisualizationRunner(
        env,
        actor,
        seed=args.seed,
        deterministic=not args.stochastic,
    )
    server = WarehouseWebSocketServer(
        runner,
        host=args.host,
        port=args.port,
        checkpoint_update=int(checkpoint["update"]) if "update" in checkpoint else None,
    )

    mode = "stochastic" if args.stochastic else "deterministic"
    print(f"Checkpoint: {checkpoint_path} (update {server.checkpoint_update})")
    print(
        "Environment: "
        f"grid={env.grid_size}x{env.grid_size}, agents={env.num_agents}, "
        f"max_steps={env.max_steps}, reservation_timeout={env.reservation_timeout}, "
        f"progress_reward_scale={env.progress_reward_scale}, "
        f"shaping_gamma={env.progress_shaping_gamma}, "
        f"potential={env.progress_potential_mode}"
    )
    print(f"Observation dimension: {obs_dim}")
    print(f"Policy mode: {mode}")
    print(f"WebSocket address: ws://{args.host}:{args.port}")
    print("The server is waiting for a Godot client.", flush=True)
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
