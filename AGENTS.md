# AgentWars-py — Coding Agent Instructions

## Rules
- **DO NOT modify `client/`**. Everything inside `client/` is the official match transport, fog-of-war board memory, profiler, and local viewer. Only edit `play.py` (and any strategy modules you add alongside `play.py`).
- **Keep `play.py` clean and fast**: each turn has a strict `deadline_ms` timeout (`turn_timeout_ms`, default 3000ms). Reaching `max_strikes` forfeits the match.

## Available Commands
```bash
# Verify syntax
python3 -m py_compile play.py client/*.py

# Run the agent (TEAM_TOKEN is required; server assigns opponent automatically)
TEAM_TOKEN=<your-team-token> python3 play.py

# Profile agent-only CPU & memory across N matches
TEAM_TOKEN=<your-team-token> python3 -m client.profile --matches 5 --server ws://localhost:8080/ws/agent
```

### Environment Variables
- `TEAM_TOKEN`: **Required.** Secret team slot token (`Slot A` or `Slot B`). Used for both dev/practice and championship servers; the client raises `ValueError` if missing.
- `SERVER_URL`: WebSocket server URL (default: `ws://localhost:8080/ws/agent`)
- `TEAM_NAME`: Optional local display name (default: `MyPythonAgent`)
- `VIEWER_PORT`: Local HTTP viewer port (default: `3000`, auto-falls back to `3001, 3002...` if busy, `0` disables)

## Architecture
- `play.py`: Entry point containing:
  - Persistent `tournament_state: dict` shared across matches
  - `setup_match(start, tournament_state) -> match_state`
  - `on_turn(state, match_state, tournament_state) -> Action`
  - `on_match_end(end, match_state, tournament_state) -> None`
- `client/` *(do not modify)*:
  - `types.py`: Protocol dataclasses, `Direction`, `Action`, `move()`, `place_bomb()`
  - `board.py`: `BoardState` (9x9 memory, 5x5 fog-of-war sync), `compute_legal_moves()`, `is_legal_move()`, `simulate_move()`
  - `viewer.py` & `viewer.html`: Local offline match viewer on `http://127.0.0.1:3000` (with port fallback `3001, 3002...`; `VIEWER_PORT=0` disables)
  - `profile.py`: Agent-only CPU & memory profiler (`python3 -m client.profile`)
  - `runner.py`: Async WebSocket runner using unified `lobby_join` with auto-reconnect and graceful rate-limit/error handling.

## Game Rules Summary
- **Board**: 9x9 grid, 0-indexed `[row, col]` (`0..8`), centre `[4, 4]`.
- **Vision**: 5x5 fog-of-war window centered on your position (`|dr| <= 2, |dc| <= 2`).
- **Movement**: 8 directions (`N, NE, E, SE, S, SW, W, NW`). Cannot move out of `0..8`, onto obstacles, onto trails, or onto visible `opp`.
- **Bombs**: A pickup spawns at `[4, 4]`. If `state.has_bomb` is `True`, you may return `place_bomb(countdown)` with `countdown` in `2..5` (destroys trails in a 3x3 blast when it detonates).
