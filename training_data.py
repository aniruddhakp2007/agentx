"""Local JSONL collection of agent-visible match trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from client.types import Action, Direction, EndInfo, StartInfo, TurnState

EPISODE_LOG_PATH = Path(__file__).resolve().parent / "training" / "episodes.jsonl"


def new_episode_context(start: StartInfo) -> dict[str, Any]:
    return {
        "initial": {
            "size": start.size,
            "seat": start.you,
            "our_start": _coord(start.pos),
            "opponent_start": _coord(start.opp_start),
            "obstacles": [_coord(pos) for pos in sorted(start.obstacles)],
            "turn_timeout_ms": start.turn_timeout_ms,
            "max_strikes": start.max_strikes,
        },
        "turns": [],
    }


def record_turn(
    match_state: dict[str, Any],
    state: TurnState,
    legal: list[Direction],
    action: Action,
) -> None:
    episode = match_state.get("_training_episode")
    if episode is None:
        episode = _episode_context_from_observation(state, match_state)
        match_state["_training_episode"] = episode

    board = state.board
    episode["turns"].append(
        {
            "t": state.t,
            "observation": {
                "pos": _coord(state.pos),
                "opp": _coord(state.opp),
                "opp_last_seen": _coord(match_state.get("opp_last_seen")),
                "opp_last_seen_turn": match_state.get("opp_last_seen_turn"),
                "obstacles": [_coord(pos) for pos in sorted(board.obstacles)],
                "trails": [_coord(pos) for pos in sorted(board.trails)],
                "visible_trails": [_coord(pos) for pos in sorted(state.trails)],
                "visited_vision": [_coord(pos) for pos in sorted(board.visited_vision)],
                "pickup": state.pickup,
                "has_bomb": state.has_bomb,
                "placed": _placed_bomb(state),
                "tracked_bomb_pos": _coord(match_state.get("tracked_bomb_pos")),
                "strikes": state.strikes,
                "deadline_ms": state.deadline_ms,
            },
            "legal_actions": list(legal),
            "action": {
                "kind": action.kind,
                "direction": action.dir,
                "countdown": action.cd,
            },
            "reward": 0.0,
            "done": False,
        }
    )


def append_episode(match_state: dict[str, Any], end: EndInfo) -> None:
    context = match_state.get("_training_episode")
    if context is None:
        return

    seat = match_state.get("you")
    if end.winner is None:
        reward = 0.0
        outcome = "draw"
    elif end.winner == seat:
        reward = 1.0
        outcome = "win"
    else:
        reward = -1.0
        outcome = "loss"

    if context["turns"]:
        context["turns"][-1]["reward"] = reward
        context["turns"][-1]["done"] = True

    episode = {
        "schema_version": 1,
        "match_id": match_state["match_id"],
        "seat": seat,
        "initial": context["initial"],
        "turns": context["turns"],
        "result": {
            "winner": end.winner,
            "reason": end.reason,
            "turn": end.t,
            "outcome": outcome,
            "terminal_reward": reward,
        },
    }
    EPISODE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EPISODE_LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(json.dumps(episode, allow_nan=False, separators=(",", ":")))
        log.write("\n")


def _episode_context_from_observation(
    state: TurnState, match_state: dict[str, Any]
) -> dict[str, Any]:
    board = state.board
    return {
        "initial": {
            "size": board.size,
            "seat": match_state.get("you"),
            "our_start": _coord(state.pos),
            "opponent_start": _coord(match_state.get("opp_last_seen", board.opp_last_seen)),
            "obstacles": [_coord(pos) for pos in sorted(board.obstacles)],
            "turn_timeout_ms": match_state.get("turn_timeout_ms"),
            "initial_from_first_observation": True,
        },
        "turns": [],
    }


def _placed_bomb(state: TurnState) -> dict[str, Any] | None:
    if state.placed is None:
        return None
    return {
        "pos": _coord(state.placed.pos),
        "placed_turn": state.placed.pt,
        "countdown": state.placed.cd,
    }


def _coord(pos: tuple[int, int] | None) -> list[int] | None:
    return list(pos) if pos is not None else None
