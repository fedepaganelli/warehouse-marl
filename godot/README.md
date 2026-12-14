# Warehouse MARL visualization

This is a procedural 3D visualization client for the Python Warehouse MARL
WebSocket server. It targets Godot 4.8 and uses only built-in Godot
nodes, meshes, materials, controls, tweens, and `WebSocketPeer`. No external
assets or plugins are required.

The project was imported and run headlessly with Godot 4.8. The scripts use the
Godot 4 WebSocketPeer polling API and built-in GDScript features.

## Run

From the repository root, start the Python simulation server first:

```bash
.venv/bin/python scripts/serve_visualization.py \
  --checkpoint checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt \
  --seed 123
```

Then open `godot/` in Godot 4.8 and run the project (F6/F5, or the Run Project
button). The client attempts to connect automatically to
`ws://127.0.0.1:8765`; use **Connect / Reconnect** if the Python server was
started later or the connection was interrupted.

## Controls

- **Play** requests environment steps at the selected speed.
- **Pause** stops sending new steps. An already requested transition is allowed
  to finish and render.
- **Step** requests exactly one environment transition.
- **Reset** requests a new episode from Python.
- The speed slider selects approximately 0.25–6 simulation steps per second.
- **Connect / Reconnect** retries the WebSocket connection.

Playback stops when Python reports a terminated or truncated episode. Reset is
always explicit; the visualizer never resets or advances the task on its own.

## Architecture

Python loads the MAPPO checkpoint, selects actions, owns all warehouse state,
and applies every transition. It sends `hello` and protocol version 1 `state`
messages over WebSocket. Godot sends only `step` and `reset` commands and
renders the returned state, including each robot’s own operational role and
transition reward/event breakdown. The client does not implement movement,
collisions, resource rules, reservations, cooperation, or agent decisions.

The 15×15 floor, shelf blocks, delivery station, four color-coded robots, four
crates, camera, lighting, and HUD are generated procedurally. Robot and resource
nodes are created from the first state and updated from subsequent server
messages. Robot movement is animated with Godot tweens, and each carried crate
tracks its carrier's cargo anchor in world space every frame. Pickup and
delivery animate the crate between its world position and its carried or
station pose.
