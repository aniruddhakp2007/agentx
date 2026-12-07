"""AgentWars Python entry point.

Keep strategy code outside ``client/``. The per-turn integration always creates a
legal fallback before any future strategy evaluation is added.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import strategy
from agent_state import decision_budget_ms, update_match_memory
from client import Action, EndInfo, StartInfo, TurnState, move, run_agent
from client.types import Direction

logger = logging.getLogger(__name__)

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
}


def setup_match(
    start: StartInfo,
    _tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Initialize state that persists for one match."""
    return {
        "match_id": start.match_id,
        "you": start.you,
        "turn_timeout_ms": start.turn_timeout_ms,
        "opp_last_seen": start.opp_start,
        "opp_last_seen_turn": 0,
        "tracked_bomb_pos": None,
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    _tournament_state: dict[str, Any],
) -> Action:
    """Return a known-legal action, with a fast fallback prepared first."""
    legal = []
    for direction in state.board.legal_moves():
        destination = state.board.simulate_move(direction)
        if destination is None:
            continue
        # The SDK move list does not account for an active bomb's occupied tile.
        if state.placed is not None and destination == state.placed.pos:
            continue
        legal.append(direction)

    if not legal:
        raise RuntimeError("Received a turn with no legal movement action")

    fallback = move(legal[0])
    update_match_memory(state, match_state)

    budget_ms = decision_budget_ms(match_state)
    if budget_ms == 0:
        return fallback

    deadline = time.perf_counter() + budget_ms / 1000
    try:
        action = _evaluate_action(state, match_state, legal, fallback, deadline)
    except (
        ArithmeticError,
        AssertionError,
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        TimeoutError,
        TypeError,
        ValueError,
    ):
        logger.exception("Strategy evaluation failed; using legal fallback")
        return fallback

    if time.perf_counter() >= deadline:
        logger.warning("Strategy exceeded its decision budget; using legal fallback")
        return fallback

    if not isinstance(action, Action):
        logger.warning("Strategy returned a non-action result; using legal fallback")
        return fallback
    if action.kind == "MOVE" and action.dir in legal:
        return action
    if action.kind == "BOMB" and state.has_bomb and action.cd in (2, 3, 4, 5):
        match_state["tracked_bomb_pos"] = state.pos
        return action

    logger.warning("Strategy returned an invalid action; using legal fallback")
    return fallback


def _evaluate_action(
    state: TurnState,
    match_state: dict[str, Any],
    legal: list[Direction],
    fallback: Action,
    deadline: float,
) -> Action:
    """Delegate action selection to the strategy within the supplied budget."""
    return strategy.evaluate_action(state, match_state, legal, fallback, deadline)


def on_match_end(
    end: EndInfo,
    _match_state: dict[str, Any],
    t_state: dict[str, Any],
) -> None:
    """Update tournament results after a match."""
    t_state["matches"] += 1
    if end.is_draw:
        t_state["draws"] += 1
    elif end.is_win:
        t_state["wins"] += 1
    else:
        t_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
