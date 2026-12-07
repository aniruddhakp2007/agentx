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
from training_data import append_episode, new_episode_context, record_turn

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
        "player_start": start.pos,
        "opponent_observed_pos": start.opp_start,
        "opponent_observed_turn": 0,
        "tracked_bomb_pos": None,
        "_training_episode": new_episode_context(start),
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    _tournament_state: dict[str, Any],
) -> Action:
    """Return a known-legal action, with a fast fallback prepared first."""
    legal = state.board.legal_moves()
    if state.placed is not None:
        # BoardState's helper checks bounds, obstacles, trails, and the
        # opponent, but does not exclude an active bomb square.
        legal = [
            direction
            for direction in legal
            if state.board.simulate_move(direction) != state.placed.pos
        ]
    if not legal:
        raise RuntimeError("Received a turn with no legal movement action")

    fallback = move(legal[0])
    strategy.observe_opponent(state, match_state)
    update_match_memory(state, match_state)

    budget_ms = decision_budget_ms(match_state)
    action = fallback
    if budget_ms > 0:
        deadline = time.perf_counter() + budget_ms / 1000
        try:
            candidate = _evaluate_action(state, match_state, legal, fallback, deadline)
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
        else:
            if time.perf_counter() >= deadline:
                logger.warning("Strategy exceeded its decision budget; using legal fallback")
            elif not isinstance(candidate, Action):
                logger.warning("Strategy returned a non-action result; using legal fallback")
            elif candidate.kind == "MOVE" and candidate.dir in legal:
                action = candidate
            elif (
                candidate.kind == "BOMB"
                and state.has_bomb
                and candidate.cd in (2, 3, 4, 5)
            ):
                match_state["tracked_bomb_pos"] = state.pos
                action = candidate
            else:
                logger.warning("Strategy returned an invalid action; using legal fallback")

    episode = match_state.get("_training_episode")
    if isinstance(episode, dict):
        initial = episode.get("initial")
        if isinstance(initial, dict):
            initial["strategy_profile"] = match_state.get(
                "start_strategy",
                "fallback",
            )
            initial["strategy_metrics"] = match_state.get(
                "start_strategy_metrics",
                {},
            )

    record_turn(match_state, state, legal, action)
    return action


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
    match_state: dict[str, Any],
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
    try:
        append_episode(match_state, end)
    except OSError:
        logger.exception("Could not save reinforcement-learning episode")


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
