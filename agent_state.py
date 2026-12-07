"""Match-scoped memory that complements the SDK's board memory."""

from __future__ import annotations

from typing import Any

from client.types import TurnState

MAX_DECISION_BUDGET_MS = 2300
RESPONSE_MARGIN_MS = 150


def decision_budget_ms(match_state: dict[str, Any]) -> int:
    """Return a bounded evaluator budget with time reserved for the client response."""
    timeout_ms = match_state.get("turn_timeout_ms", 3000)
    if not isinstance(timeout_ms, int):
        return 0
    return min(MAX_DECISION_BUDGET_MS, max(0, timeout_ms - RESPONSE_MARGIN_MS))


def update_match_memory(state: TurnState, match_state: dict[str, Any]) -> None:
    """Remember opponent sightings and account for globally visible bomb blasts."""
    if state.opp is not None:
        match_state["opp_last_seen"] = state.opp
        match_state["opp_last_seen_turn"] = state.t

    previous_bomb = match_state.get("tracked_bomb_pos")
    if previous_bomb is not None and state.placed is None:
        bomb_row, bomb_col = previous_bomb
        state.board.trails.difference_update(
            (row, col)
            for row, col in tuple(state.board.trails)
            if max(abs(row - bomb_row), abs(col - bomb_col)) <= 1
        )
        match_state["tracked_bomb_pos"] = None

    if state.placed is not None:
        match_state["tracked_bomb_pos"] = state.placed.pos
