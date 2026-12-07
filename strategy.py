"""Fast survival-first policy for the AgentWars Isolation Arena starter."""

from __future__ import annotations

from collections import deque
from math import sqrt
from time import perf_counter

from client import CENTRE, DIR_DELTAS, DIRECTIONS, Action, TurnState, move, place_bomb
from client.types import Direction


def observe_opponent(state: TurnState, match_state: dict) -> None:
    """Track one- and two-step opponent movement from consecutive sightings."""
    opponent = state.opp
    if opponent is None:
        match_state["opp_motion_history"] = ()
        match_state["opp_motion_pattern"] = None
        return

    previous = match_state.get(
        "opponent_observed_pos",
        match_state.get("opp_last_seen", state.board.opp_last_seen),
    )
    previous_turn = match_state.get(
        "opponent_observed_turn",
        match_state.get("opp_last_seen_turn", 0),
    )
    consecutive = (
        isinstance(previous, tuple)
        and len(previous) == 2
        and isinstance(previous_turn, int)
        and state.t == previous_turn + 1
    )
    if not consecutive:
        match_state["opp_motion_history"] = ()
        match_state["opp_motion_pattern"] = None
    else:
        motion = (opponent[0] - previous[0], opponent[1] - previous[1])
        if motion != (0, 0) and max(abs(motion[0]), abs(motion[1])) == 1:
            history = tuple(match_state.get("opp_motion_history", ()))
            history = (*history[-1:], motion)
            match_state["opp_motion_history"] = history
            match_state["opp_motion_pattern"] = (
                "straight" if len(history) == 2 and history[0] == history[1]
                else "turning" if len(history) == 2
                else "single"
            )
            match_state["opp_last_motion"] = motion
            match_state["opp_motion_turn"] = state.t
            if state.t <= 5 and "opp_opening_style" not in match_state:
                player_start = match_state.get("player_start", state.pos)
                previous_distance = _chebyshev(previous, player_start)
                current_distance = _chebyshev(opponent, player_start)
                if current_distance < previous_distance:
                    style = "pressing"
                elif current_distance > previous_distance:
                    style = "retreating"
                elif motion[1] < 0:
                    style = "flank_left"
                elif motion[1] > 0:
                    style = "flank_right"
                else:
                    style = "lateral"
                match_state["opp_opening_style"] = style
        else:
            match_state["opp_motion_history"] = ()
            match_state["opp_motion_pattern"] = None

    match_state["opponent_observed_pos"] = opponent
    match_state["opponent_observed_turn"] = state.t


def evaluate_action(
    state: TurnState,
    match_state: dict,
    legal: list[Direction],
    fallback: Action,
    deadline: float,
) -> Action:
    """Return a scored action, or the legal fallback when the budget expires."""
    try:
        return _evaluate_action(state, match_state, legal, fallback, deadline)
    except TimeoutError:
        return fallback


def _evaluate_action(
    state: TurnState,
    match_state: dict,
    legal: list[Direction],
    fallback: Action,
    deadline: float,
) -> Action:
    """Rank legal actions within the monotonic deadline supplied by play.py."""
    board = state.board
    if not legal:
        return fallback
    _check_deadline(deadline)

    best_action = fallback
    best_key = (float("-inf"), float("-inf"), float("-inf"))
    best_mobility_quality = float("-inf")
    start_strategy = match_state.get("start_strategy")
    if start_strategy not in ("corridor", "territory", "balanced"):
        if state.t <= 1:
            start_strategy, strategy_metrics = _select_start_strategy(
                state,
                match_state,
                deadline,
            )
        else:
            start_strategy, strategy_metrics = "balanced", {}
        match_state["start_strategy"] = start_strategy
        match_state["start_strategy_metrics"] = strategy_metrics

    blocked = set(board.obstacles) | set(board.trails) | {board.pos}
    if state.placed is not None:
        blocked.add(state.placed.pos)

    # The visible opponent cannot be entered. When it is hidden, the last seen
    # square is likely a trail, so treat it as unavailable for space estimates.
    opponent = board.opp
    if opponent is not None:
        blocked.add(opponent)
    else:
        last_seen = match_state.get("opp_last_seen", board.opp_last_seen)
        if last_seen is not None and last_seen != board.pos:
            blocked.add(last_seen)

    enemy_targets = _opponent_targets(state)
    possible_opponents = (
        _possible_opponent_positions(state, match_state, blocked)
        if board.opp is None
        else set()
    )

    for direction in legal:
        _check_deadline(deadline)

        destination = board.simulate_move(direction)
        if destination is None:
            continue
        if state.placed is not None and destination == state.placed.pos:
            # The SDK's move helper does not include the active bomb square in
            # its legality check, but the game rules say that square is blocked.
            continue

        first_exits = _neighbor_count(board, destination, blocked)
        first_space = 0.0
        viable_continuations = 0
        route_quality = 0.0
        sustained_exits = 0
        if first_exits == 0:
            score = -1000.0
        else:
            first_space = _reachable_space(board, destination, blocked, deadline)
            route_quality = _route_horizon_score(
                board,
                destination,
                blocked,
                3,
                deadline,
            )
            best_mobility_quality = max(
                best_mobility_quality,
                route_quality + 0.12 * first_space,
            )
            # On the next move, the square just left also becomes a trail.
            second_blocked = blocked | {destination}
            future_best = 0.0
            future_exists = False
            for next_pos in _neighbors(board, destination, second_blocked):
                _check_deadline(deadline)
                future_exists = True
                next_exits = _neighbor_count(board, next_pos, second_blocked)
                if next_exits:
                    viable_continuations += 1
                sustained_exits = max(
                    sustained_exits,
                    min(first_exits, next_exits),
                )
                next_blocked = second_blocked | {next_pos}
                next_space = _reachable_space(board, next_pos, next_blocked, deadline)
                value = next_space + 2.4 * next_exits
                if value > future_best:
                    future_best = value

            score = 0.22 * first_space + (future_best if future_exists else -100.0)
            score += 1.8 * first_exits
            score += 4.0 * sustained_exits
            score += 5.0 * _route_horizon_score(
                board,
                destination,
                blocked,
                4,
                deadline,
            )
            if possible_opponents:
                score += (
                    0.4
                    / sqrt(len(possible_opponents))
                    * _hidden_territory_advantage(
                        board,
                        destination,
                        possible_opponents,
                        blocked,
                        deadline,
                    )
                )
                if any(
                    _chebyshev(destination, position) <= 2
                    for position in possible_opponents
                ):
                    score -= 35.0
            score += _opening_strategy_bonus(state, match_state, destination)
            if not possible_opponents:
                # Prefer similarly valuable routes that retain multiple follow-ups.
                score += 1.5 * min(max(viable_continuations - 1, 0), 3)

        score += _start_strategy_bonus(
            start_strategy,
            first_space,
            route_quality,
            sustained_exits,
        )

        if state.pickup and destination == CENTRE:
            # The bomb is optional; reward a safe pickup without making it a
            # reason to enter a poor or constrained region.
            score += -3.0 if destination in enemy_targets else 3.0

        if board.opp is not None and enemy_targets:
            response_scores = []
            weighted_response_total = 0.0
            response_weight_total = 0.0
            for enemy_destination in enemy_targets:
                _check_deadline(deadline)
                if enemy_destination == destination:
                    response_score = _collision_action_score(
                        state, destination, deadline
                    )
                else:
                    response_score = _joint_move_score(
                        state,
                        destination,
                        enemy_destination,
                        score,
                        deadline,
                    )
                response_scores.append(response_score)
                response_weight = _opponent_response_weight(
                    state,
                    match_state,
                    enemy_destination,
                )
                weighted_response_total += response_score * response_weight
                response_weight_total += response_weight
            score = min(response_scores)
            average_response_score = weighted_response_total / response_weight_total
        else:
            average_response_score = score

        if state.placed is not None:
            distance = _chebyshev(destination, state.placed.pos)
            if distance <= 1:
                penalty = _active_bomb_penalty(state)
                score -= penalty
                average_response_score -= penalty

        if score < 10000.0:
            perimeter_penalty = _perimeter_commitment_penalty(
                board,
                destination,
                legal,
            )
            score -= perimeter_penalty
            average_response_score -= perimeter_penalty

        # Preserve maximin as the primary objective; prefer the better average
        # response and larger first-step room only when worst cases tie.
        score_key = (score, average_response_score, first_space)
        if score_key > best_key:
            best_key = score_key
            best_action = move(direction)

    if best_key[0] >= 10000.0:
        return best_action

    # Prefer a forced elimination only when every opponent escape is ruled out
    # and our route avoids every projected position.
    if state.has_bomb and state.opp is not None and enemy_targets:
        for countdown in (2, 3, 4, 5):
            _check_deadline(deadline)
            can_escape, opponent_positions = _opponent_escape_analysis(
                board, state.opp, countdown, deadline
            )
            if not can_escape and _self_can_escape(
                board, countdown, opponent_positions, deadline
            ):
                return place_bomb(countdown)

        trap_countdown = _bomb_trap_countdown(state, match_state, deadline)
        if trap_countdown is not None:
            return place_bomb(trap_countdown)

        # A nonlethal rescue must be both necessary and visibly safer than the
        # normal route; never spend the bomb while ordinary moves remain viable.
        if len(legal) <= 2 and best_mobility_quality <= 0.0:
            rescue_countdown = _bomb_rescue_countdown(
                state,
                best_mobility_quality,
                deadline,
            )
            if rescue_countdown is not None:
                return place_bomb(rescue_countdown)

    return best_action


def _bomb_trap_countdown(
    state: TurnState,
    match_state: dict,
    deadline: float,
) -> int | None:
    """Bomb only when a tracked opponent enters a constrained, inescapable blast."""
    board = state.board
    opponent = state.opp
    motion = match_state.get("opp_last_motion")
    pattern = match_state.get("opp_motion_pattern")
    if (
        opponent is None
        or not isinstance(motion, tuple)
        or len(motion) != 2
        or any(not isinstance(delta, int) or abs(delta) > 1 for delta in motion)
        or motion == (0, 0)
        or match_state.get("opp_motion_turn") != state.t
        or pattern not in {"single", "straight"}
    ):
        return None

    opponent_targets = _opponent_targets(state)
    if not opponent_targets or len(opponent_targets) > 2:
        return None
    predicted = (opponent[0] + motion[0], opponent[1] + motion[1])
    if (
        predicted not in opponent_targets
        or _chebyshev(predicted, board.pos) > 1
        or _chebyshev(predicted, board.pos) >= _chebyshev(opponent, board.pos)
        or (pattern == "single" and len(opponent_targets) > 1)
    ):
        return None

    for countdown in (2, 3):
        _check_deadline(deadline)
        can_escape, opponent_positions = _opponent_trail_escape_analysis(
            board,
            opponent,
            countdown,
            deadline,
        )
        if can_escape:
            continue
        if _self_can_escape(board, countdown, opponent_positions, deadline):
            return countdown
    return None


def _select_start_strategy(
    state: TurnState,
    match_state: dict,
    deadline: float,
) -> tuple[str, dict[str, int | None]]:
    """Choose a map profile from start exits and the reachable obstacle region."""
    board = state.board
    opponent = state.opp or match_state.get(
        "opp_last_seen",
        board.opp_last_seen,
    )
    blocked = set(board.obstacles) | set(board.trails) | {board.pos}
    if opponent is not None and opponent != board.pos:
        blocked.add(opponent)

    start_exits = _neighbor_count(board, board.pos, blocked)
    reachable_cells = len(_distances(board, board.pos, blocked, deadline))
    opponent_distance = (
        _chebyshev(board.pos, opponent)
        if isinstance(opponent, tuple) and len(opponent) == 2
        else None
    )
    if start_exits <= 2 or reachable_cells <= 18:
        profile = "corridor"
    elif start_exits >= 5 and reachable_cells >= 42:
        profile = "territory"
    else:
        profile = "balanced"

    return profile, {
        "start_exits": start_exits,
        "reachable_cells": reachable_cells,
        "opponent_distance": opponent_distance,
    }


def _start_strategy_bonus(
    profile: str,
    reachable_space: float,
    route_quality: float,
    sustained_exits: int,
) -> float:
    if profile == "territory":
        return 0.15 * reachable_space
    if profile == "corridor":
        return 1.5 * route_quality + 1.5 * sustained_exits
    return 0.0


def _perimeter_commitment_penalty(
    board,
    destination: tuple[int, int],
    legal: list[Direction],
) -> float:
    """Discourage entering the outer two rings while an inward move remains."""
    if board.opp is None:
        return 0.0

    row, col = destination
    depth = min(row, col, board.size - 1 - row, board.size - 1 - col)
    if depth >= 2:
        return 0.0

    has_interior_alternative = any(
        (target := board.simulate_move(direction)) is not None
        and min(
            target[0],
            target[1],
            board.size - 1 - target[0],
            board.size - 1 - target[1],
        ) >= 2
        for direction in legal
    )
    if not has_interior_alternative:
        return 0.0
    return 48.0 if depth == 0 else 24.0


def _opening_strategy_bonus(
    state: TurnState,
    match_state: dict,
    destination: tuple[int, int],
) -> float:
    """Apply a small opening bias only after a consecutive opponent sighting."""
    if state.t > 5:
        return 0.0
    style = match_state.get("opp_opening_style")
    if style == "pressing":
        last_seen = match_state.get("opp_last_seen", state.board.opp_last_seen)
        if last_seen is not None:
            return 1.5 * max(
                0,
                _chebyshev(destination, last_seen)
                - _chebyshev(state.pos, last_seen),
            )
    elif style == "retreating":
        return 1.2 * max(
            0,
            _chebyshev(state.pos, CENTRE) - _chebyshev(destination, CENTRE),
        )
    elif style == "flank_left":
        return 1.5 * max(0, destination[1] - state.pos[1])
    elif style == "flank_right":
        return 1.5 * max(0, state.pos[1] - destination[1])
    return 0.0


def _opponent_response_weight(
    state: TurnState,
    match_state: dict,
    destination: tuple[int, int],
) -> float:
    motion = match_state.get("opp_last_motion")
    if (
        state.opp is None
        or not isinstance(motion, tuple)
        or len(motion) != 2
        or match_state.get("opp_motion_turn") != state.t
    ):
        return 1.0
    predicted = (state.opp[0] + motion[0], state.opp[1] + motion[1])
    if destination != predicted:
        return 1.0
    if match_state.get("opp_motion_pattern") == "straight":
        return 5.0
    if match_state.get("opp_motion_pattern") == "turning":
        return 2.5
    return 4.0 if match_state.get("opp_opening_style") == "pressing" else 2.0


def _bomb_rescue_countdown(
    state: TurnState,
    normal_quality: float,
    deadline: float,
) -> int | None:
    """Use a bomb to reopen a constrained route only when escape is provable."""
    board = state.board
    for countdown in (2, 3):
        _check_deadline(deadline)
        can_escape, opponent_positions = _opponent_escape_analysis(
            board,
            state.opp,
            countdown,
            deadline,
        )
        if not can_escape:
            continue

        blast = {
            (row, col)
            for row in range(board.size)
            for col in range(board.size)
            if _chebyshev((row, col), board.pos) <= 1
        }
        if len(set(board.trails) & blast) < 2:
            continue

        routes = _self_escape_routes(
            board,
            countdown,
            opponent_positions,
            deadline,
        )
        if not routes:
            continue

        future_opponent_positions = opponent_positions[countdown + 1]
        best_quality = float("-inf")
        for route in routes:
            _check_deadline(deadline)
            endpoint = route[-1]
            future_blocked = (
                set(board.obstacles)
                | (set(board.trails) - blast)
                | future_opponent_positions
            )
            future_blocked.update(
                position for position in route[:-1] if position not in blast
            )
            future_blocked.discard(endpoint)
            quality = _route_horizon_score(
                board,
                endpoint,
                future_blocked,
                3,
                deadline,
            )
            quality += 0.12 * _reachable_space(
                board,
                endpoint,
                future_blocked,
                deadline,
            )
            best_quality = max(best_quality, quality)

        if best_quality >= normal_quality + 2.0:
            return countdown
    return None


def _neighbors(board, pos, blocked: set[tuple[int, int]]):
    row, col = pos
    for direction in DIRECTIONS:
        dr, dc = DIR_DELTAS[direction]
        target = (row + dr, col + dc)
        if board.in_bounds(*target) and target not in blocked:
            yield target


def _neighbor_count(board, pos, blocked: set[tuple[int, int]]) -> int:
    return sum(1 for _ in _neighbors(board, pos, blocked))


def _reachable_space(board, start, blocked: set[tuple[int, int]], deadline: float) -> float:
    """Weighted flood fill; unknown cells count less than recently visible ones."""
    seen = {start}
    queue = deque([start])
    total = 0.0
    while queue:
        _check_deadline(deadline)
        cell = queue.popleft()
        if board.in_vision(*cell):
            total += 1.0
        elif cell in board.visited_vision:
            total += 0.78
        else:
            total += 0.55

        for nxt in _neighbors(board, cell, blocked):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return total


def _territory_advantage(
    board, ours, theirs, blocked: set[tuple[int, int]], deadline: float
) -> float:
    """Estimate post-move territory by comparing both players' BFS distances."""
    our_distances = _distances(board, ours, blocked, deadline)
    their_distances = _distances(board, theirs, blocked, deadline)
    return _territory_advantage_from_distances(
        board,
        our_distances,
        their_distances,
        blocked,
        deadline,
    )


def _hidden_territory_advantage(
    board,
    ours: tuple[int, int],
    possible_opponents: set[tuple[int, int]],
    blocked: set[tuple[int, int]],
    deadline: float,
) -> float:
    """Compare our reachable territory with the opponent's plausible map region."""
    our_distances = _distances(board, ours, blocked, deadline)
    opponent_blocked = (blocked - possible_opponents) | {ours}
    opponent_distances = _multi_source_distances(
        board,
        possible_opponents,
        opponent_blocked,
        deadline,
    )
    return _territory_advantage_from_distances(
        board,
        our_distances,
        opponent_distances,
        opponent_blocked,
        deadline,
    )


def _multi_source_distances(
    board,
    starts: set[tuple[int, int]],
    blocked: set[tuple[int, int]],
    deadline: float,
) -> dict[tuple[int, int], int]:
    distances = {pos: 0 for pos in starts if pos not in blocked}
    queue = deque(distances)
    while queue:
        _check_deadline(deadline)
        cell = queue.popleft()
        for nxt in _neighbors(board, cell, blocked):
            if nxt not in distances:
                distances[nxt] = distances[cell] + 1
                queue.append(nxt)
    return distances


def _territory_advantage_from_distances(
    board,
    our_distances: dict[tuple[int, int], int],
    their_distances: dict[tuple[int, int], int],
    blocked: set[tuple[int, int]],
    deadline: float,
) -> float:
    advantage = 0.0
    for row in range(board.size):
        _check_deadline(deadline)
        for col in range(board.size):
            cell = (row, col)
            if cell in blocked:
                continue
            our_distance = our_distances.get(cell)
            their_distance = their_distances.get(cell)
            if our_distance is None and their_distance is None:
                continue
            if our_distance is None:
                share = -1.0
            elif their_distance is None:
                share = 1.0
            elif our_distance < their_distance:
                share = 1.0
            elif our_distance > their_distance:
                share = -1.0
            else:
                share = 0.0

            if board.in_vision(row, col):
                weight = 1.0
            elif cell in board.visited_vision:
                weight = 0.78
            else:
                weight = 0.55
            advantage += share * weight
    return advantage


def _collision_action_score(
    state: TurnState,
    contested: tuple[int, int],
    deadline: float,
) -> float:
    """Score the resulting state when both players collide and remain in place."""
    board = state.board
    opponent = board.opp
    if opponent is None:
        return 0.0

    blocked = set(board.obstacles) | set(board.trails) | {contested}
    if state.placed is not None:
        blocked.add(state.placed.pos)

    own_exits = _neighbor_count(board, board.pos, blocked | {opponent})
    opponent_exits = _neighbor_count(board, opponent, blocked | {board.pos})
    if state.placed is None:
        if own_exits == 0:
            return 0.0 if opponent_exits == 0 else -10000.0
        if opponent_exits == 0:
            return 10000.0

    occupied = blocked | {board.pos, opponent}
    first_space = _reachable_space(board, board.pos, occupied, deadline)
    future_best = 0.0
    for next_pos in _neighbors(board, board.pos, occupied):
        _check_deadline(deadline)
        next_blocked = occupied | {next_pos}
        next_space = _reachable_space(board, next_pos, next_blocked, deadline)
        value = next_space + 2.4 * _neighbor_count(board, next_pos, next_blocked)
        future_best = max(future_best, value)

    advantage = _territory_advantage(
        board,
        board.pos,
        opponent,
        occupied,
        deadline,
    )
    score = (
        0.22 * first_space
        + future_best
        + 1.8 * own_exits
        + 0.55 * advantage
        + 0.75 * (own_exits - opponent_exits)
        + 4.0 * _escape_route_reserve(board, board.pos, occupied, own_exits, deadline)
    )
    if state.pickup and contested == CENTRE:
        score -= 3.0
    return score


def _joint_move_score(
    state: TurnState,
    ours: tuple[int, int],
    theirs: tuple[int, int],
    baseline_score: float,
    deadline: float,
) -> float:
    """Score one non-collision simultaneous response after both moves resolve."""
    board = state.board
    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {board.pos, board.opp, ours, theirs}
    )
    if state.placed is not None:
        blocked.add(state.placed.pos)

    our_exits = _neighbor_count(board, ours, blocked)
    their_exits = _neighbor_count(board, theirs, blocked)
    if state.placed is None:
        if our_exits == 0:
            return 0.0 if their_exits == 0 else -10000.0
        if their_exits == 0:
            return 10000.0

    advantage = _territory_advantage(board, ours, theirs, blocked, deadline)
    route_reserve = _escape_route_reserve(board, ours, blocked, our_exits, deadline)
    response_route = _route_horizon_score(board, ours, blocked, 3, deadline)
    opponent_route = _route_horizon_score(board, theirs, blocked, 2, deadline)
    return (
        baseline_score
        + 0.55 * advantage
        + 1.8 * (our_exits - their_exits)
        + 4.0 * route_reserve
        + 3.0 * response_route
        - 1.5 * opponent_route
    )


def _escape_route_reserve(
    board,
    start: tuple[int, int],
    blocked: set[tuple[int, int]],
    first_exits: int,
    deadline: float,
) -> int:
    """Measure exits that remain after taking one of the current exits."""
    best_reserve = 0
    for next_pos in _neighbors(board, start, blocked):
        _check_deadline(deadline)
        next_blocked = blocked | {start, next_pos}
        next_exits = _neighbor_count(board, next_pos, next_blocked)
        best_reserve = max(best_reserve, min(first_exits, next_exits))
    return best_reserve


def _route_horizon_score(
    board,
    start: tuple[int, int],
    blocked: set[tuple[int, int]],
    depth: int,
    deadline: float,
) -> float:
    exits = tuple(_neighbors(board, start, blocked))
    _check_deadline(deadline)
    if not exits:
        return -50.0
    if depth == 0:
        return float(len(exits))

    next_blocked = blocked | {start}
    return len(exits) + 0.8 * max(
        _route_horizon_score(board, destination, next_blocked, depth - 1, deadline)
        for destination in exits
    )


def _distances(
    board, start, blocked: set[tuple[int, int]], deadline: float
) -> dict[tuple[int, int], int]:
    distances = {start: 0}
    queue = deque([start])
    while queue:
        _check_deadline(deadline)
        cell = queue.popleft()
        for nxt in _neighbors(board, cell, blocked):
            if nxt not in distances:
                distances[nxt] = distances[cell] + 1
                queue.append(nxt)
    return distances


def _possible_opponent_positions(
    state: TurnState,
    match_state: dict,
    blocked: set[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Project a recent sighting through legal cells, excluding visible locations."""
    board = state.board
    last_seen = match_state.get("opp_last_seen", board.opp_last_seen)
    last_seen_turn = match_state.get("opp_last_seen_turn", 0)
    if not isinstance(last_seen, tuple) or len(last_seen) != 2:
        return set()
    if not isinstance(last_seen_turn, int):
        return set()

    age = max(0, state.t - last_seen_turn)
    if age > 16:
        return set()

    possible = {last_seen}
    for _ in range(age):
        possible = {
            destination
            for position in possible
            for destination in _neighbors(board, position, blocked)
        }
        if not possible:
            break
    return {
        position
        for position in possible
        if not board.in_vision(*position)
    }


def _opponent_targets(state: TurnState) -> set[tuple[int, int]]:
    """Possible one-turn opponent destinations when its location is visible."""
    board = state.board
    if board.opp is None:
        return set()
    blocked = set(board.obstacles) | set(board.trails) | {board.pos, board.opp}
    if state.placed is not None:
        blocked.add(state.placed.pos)
    return set(_neighbors(board, board.opp, blocked))


def _active_bomb_penalty(state: TurnState) -> float:
    bomb = state.placed
    if bomb is None:
        return 0.0
    if bomb.cd is not None:
        remaining = bomb.pt + bomb.cd - state.t
        if remaining <= 0:
            return 100.0
        return max(12.0, 90.0 / (remaining + 1))

    # An opponent's fuse may be hidden; assume the earliest legal detonation.
    earliest_remaining = bomb.pt + 2 - state.t
    if earliest_remaining <= 0:
        return 100.0
    return max(15.0, 80.0 / (earliest_remaining + 1))


def _opponent_escape_analysis(board, opponent, countdown: int, deadline: float):
    """Find opponent positions reachable before detonation, overestimating mobility.

    The opponent moves during our placement turn and on every countdown turn.
    Trails are ignored after the placement turn, giving the opponent extra routes.
    """
    bomb_pos = board.pos
    current_walls = set(board.obstacles) | set(board.trails) | {board.pos, opponent}
    first_moves = list(_neighbors(board, opponent, current_walls))
    reachable_by_step = [set() for _ in range(countdown + 2)]
    if not first_moves:
        # No normal move means the match is already won before bomb placement.
        return True, reachable_by_step

    reachable_by_step[1].update(first_moves)
    future_walls = set(board.obstacles) | {bomb_pos, opponent}
    frontier = set(first_moves)
    for step in range(2, countdown + 2):
        _check_deadline(deadline)
        frontier = {
            nxt
            for position in frontier
            for nxt in _neighbors(board, position, future_walls)
        }
        reachable_by_step[step].update(frontier)

    can_escape = any(
        _chebyshev(position, bomb_pos) > 1
        for position in reachable_by_step[countdown + 1]
    )
    return can_escape, reachable_by_step


def _opponent_trail_escape_analysis(
    board,
    opponent,
    countdown: int,
    deadline: float,
):
    """Track legal opponent paths, including the trails they leave before detonation."""
    bomb_pos = board.pos
    static_walls = set(board.obstacles) | set(board.trails) | {bomb_pos}
    reachable_by_step = [set() for _ in range(countdown + 2)]
    path = {opponent}
    final_step = countdown + 1

    def search(position, step: int) -> None:
        _check_deadline(deadline)
        if step == final_step:
            reachable_by_step[step].add(position)
            return

        next_positions = tuple(
            _neighbors(board, position, static_walls | path)
        )
        for destination in next_positions:
            path.add(destination)
            reachable_by_step[step + 1].add(destination)
            search(destination, step + 1)
            path.remove(destination)

    search(opponent, 0)
    final_positions = reachable_by_step[final_step]
    can_escape = not final_positions or any(
        _chebyshev(position, bomb_pos) > 1
        for position in final_positions
    )
    return can_escape, reachable_by_step


def _self_can_escape(board, countdown: int, opponent_positions, deadline: float) -> bool:
    """Require a known route out that avoids possible simultaneous collisions."""
    bomb_pos = board.pos
    static_walls = set(board.obstacles) | set(board.trails) | {bomb_pos}
    if board.opp is not None:
        static_walls.add(board.opp)
    elif board.opp_last_seen is not None:
        static_walls.add(board.opp_last_seen)
    path = {bomb_pos}

    def has_safe_route(pos, steps_left: int, step: int) -> bool:
        _check_deadline(deadline)
        if steps_left == 0:
            return (
                _chebyshev(pos, bomb_pos) > 1
                and pos not in opponent_positions[countdown + 1]
            )
        for nxt in _neighbors(board, pos, static_walls | path):
            if not board.in_vision(*nxt) or nxt in opponent_positions[step + 1]:
                continue
            path.add(nxt)
            if has_safe_route(nxt, steps_left - 1, step + 1):
                path.remove(nxt)
                return True
            path.remove(nxt)
        return False

    return has_safe_route(bomb_pos, countdown, 0)


def _self_escape_routes(board, countdown: int, opponent_positions, deadline: float):
    """Enumerate short visible routes that stay clear of opponent reachability."""
    bomb_pos = board.pos
    static_walls = set(board.obstacles) | set(board.trails) | {bomb_pos}
    if board.opp is not None:
        static_walls.add(board.opp)
    elif board.opp_last_seen is not None:
        static_walls.add(board.opp_last_seen)

    path = [bomb_pos]
    visited = {bomb_pos}
    routes = []

    def search(pos: tuple[int, int], step: int) -> None:
        _check_deadline(deadline)
        if step == countdown:
            if (
                _chebyshev(pos, bomb_pos) > 1
                and pos not in opponent_positions[countdown + 1]
            ):
                routes.append(tuple(path))
            return
        for nxt in _neighbors(board, pos, static_walls | visited):
            if (
                not board.in_vision(*nxt)
                or nxt in opponent_positions[step + 1]
            ):
                continue
            visited.add(nxt)
            path.append(nxt)
            search(nxt, step + 1)
            path.pop()
            visited.remove(nxt)

    search(bomb_pos, 0)
    return routes


def _chebyshev(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _check_deadline(deadline: float) -> None:
    if perf_counter() >= deadline:
        raise TimeoutError("strategy evaluation deadline reached")
