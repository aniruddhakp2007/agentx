# AgentX — AgentWars Python agent

Python agent for **IEEE BIT CIS AgentWars: Isolation Arena**.

> **Important:** **DO NOT modify `client/`**. All your bot logic belongs in `play.py` (or helper modules you import from `play.py`).

## Setup

Requires Python 3.11+ and `websockets>=12.0`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Available Commands

```bash
# Syntax / compile check
python3 -m py_compile play.py client/*.py

# Run your agent (TEAM_TOKEN is required)
TEAM_TOKEN=<your-team-token> python3 play.py

# Run against a specific server URL
TEAM_TOKEN=<your-team-token> SERVER_URL=ws://<host>:8080/ws/agent python3 play.py

# Profile agent-only setup_match / on_turn / on_match_end CPU & memory cost
TEAM_TOKEN=<your-team-token> python3 -m client.profile --matches 5 --server ws://localhost:8080/ws/agent
```

## Configuration (Environment Variables)

All settings can be configured via environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `TEAM_TOKEN` | *(required)* | Secret team slot token (`Slot A` or `Slot B`). Client exits with an error if missing. |
| `SERVER_URL` | `ws://localhost:8080/ws/agent` | AgentWars server WebSocket URL |
| `TEAM_NAME` | `MyPythonAgent` | Optional local display name |
| `VIEWER_PORT` | `3000` | Local viewer port (`3001, 3002...` fallback if in use; `0` disables) |

## Implementing Your Agent (`play.py`)

Edit `play.py` and implement:

- `setup_match(start, tournament_state)` — Called when a match starts (`start` has `match_id`, `you`, `pos`, `opp_start`, `obstacles`, `turn_timeout_ms`, `max_strikes`). Return a `match_state` object/dict.
- `on_turn(state, match_state, tournament_state)` — Called on each turn. Return `move(direction)` (`"N"`, `"NE"`, `"E"`, `"SE"`, `"S"`, `"SW"`, `"W"`, `"NW"`) or `place_bomb(countdown)` (`2..5` when `state.has_bomb` is `True`).
- `on_match_end(end, match_state, tournament_state)` — Called when a match finishes (`end.winner`, `end.reason`, `end.t`).

### Helpful Board Utilities (`client`)

`state` (a `TurnState`) includes `state.board` (`BoardState`) with:
- `state.board.legal_moves()` — List of legal directions from your current position
- `state.board.is_legal_move(direction)` — Check if a direction is legal
- `state.board.simulate_move(direction)` — Returns `(row, col)` if legal, else `None`
- `state.board.in_vision(row, col)` — Whether `[row, col]` is in the current 5x5 fog-of-war window
- `state.board.trails` / `state.board.obstacles` / `state.board.opp` — Remembered and visible board state

## Agent integration

`play.py` uses the SDK's current legal-move list to prepare a valid fallback before
doing any strategy work. `agent_state.py` supplements the SDK's 5×5 board memory
with the opponent's last visible position and known bomb-blast trail clearing.
Fixed obstacles remain blocked after a blast.

The event deadline is 3 seconds. `decision_budget_ms` caps strategy evaluation at
2.3 seconds and reserves 150 ms for action serialization and response handling.
The evaluator hook receives a monotonic deadline. If it raises a recoverable
error (`ArithmeticError`, `AssertionError`, `AttributeError`, `IndexError`,
`KeyError`, `RuntimeError`, `TimeoutError`, `TypeError`, or `ValueError`), exceeds
its budget, or returns an invalid action, the agent logs the issue and uses its
precomputed legal fallback. Other exceptions remain visible instead of being
silently swallowed. The evaluator should check the deadline during its search
because synchronous Python work cannot be forcibly interrupted. `play.py`
delegates to `strategy.evaluate_action(state, match_state, legal, fallback,
deadline)`; the strategy receives the same deadline and must return a legal
movement action, an eligible bomb action, or the supplied fallback.
For visible opponents, it evaluates the worst plausible simultaneous response.
Shared destinations are scored as collisions—both players stay put and the
contested square becomes blocked—rather than as successful movement.
For other joint moves, it treats both prior positions as trails and both
destinations as occupied, checks immediate no-exit wins/losses/draws, then
compares remaining territory and exits. When two moves have the same worst
response, it prefers the one with the better average response and more
first-step room. The evaluator also rewards a two-step escape-route reserve,
favoring moves that preserve multiple exits after the next move over fragile
corridors with more speculative reachable area.
When the opponent is visible, it penalizes committing to the outer two board
rings if an inward legal move remains, while still allowing an edge route when
the interior is blocked.
When a bomb is available, a fresh heading into the blast zone from a corridor
with at most two exits can trigger a 2- or 3-turn trap only if a trail-aware
search finds no opponent escape before detonation and confirms our own safe
route out. Stale or ambiguous headings, open opponent routes, and unsafe exits
do not trigger this tactic.

At match start, the evaluator classifies the obstacle map as `corridor`,
`territory`, or `balanced`, using the starting cell's legal exits and reachable
region. The selected profile adjusts route-preservation or area weights without
overriding worst-case survival checks. Each saved episode records that profile
and its start-map metrics in `initial` for comparing results across matches.

Outcome-only records from the first two reported mock-server matches are in
`training/match_results.jsonl`. They can support win-rate tracking, but are not
reinforcement-learning episodes: per-turn observations, chosen actions, and
rewards were not recorded.

Completed matches now append one JSONL episode to the local, git-ignored
`training/episodes.jsonl`. Each turn stores the agent-visible board memory,
legal actions, chosen action, and a reward; the final turn gets the terminal
reward (`+1` win, `0` draw, `-1` loss). No resume token, raw protocol message,
or hidden server state is logged. Episodes are written when a match ends, so an
interrupted match may not be saved. This collects data; it does not train or
change the policy automatically.

## Local Match Viewer

The local viewer opens automatically when `play.py` starts. If your system cannot
launch a browser, open the URL logged at startup (usually `http://127.0.0.1:3000`)
while the agent is running to inspect:
- 9x9 grid with bright 5x5 fog-of-war vision box and dimmed remembered trails/cells
- Turn scrubber, HUD (turn, strikes, bomb status, match result), and live event log
