"""Fast survival-first policy for the AgentWars Isolation Arena starter."""

from __future__ import annotations

from collections import deque
from math import sqrt
from time import perf_counter

from client import CENTRE, DIR_DELTAS, DIRECTIONS, Action, TurnState, move, place_bomb
from client.types import Direction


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
        if first_exits == 0:
            score = -1000.0
        else:
            first_space = _reachable_space(board, destination, blocked, deadline)
            # On the next move, the square just left also becomes a trail.
            second_blocked = blocked | {destination}
            future_best = 0.0
            future_exists = False
            sustained_exits = 0
            for next_pos in _neighbors(board, destination, second_blocked):
                _check_deadline(deadline)
                future_exists = True
                next_exits = _neighbor_count(board, next_pos, second_blocked)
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

        if state.pickup and destination == CENTRE:
            # The bomb is optional; reward a safe pickup without making it a
            # reason to enter a poor or constrained region.
            score += -3.0 if destination in enemy_targets else 3.0

        if board.opp is not None and enemy_targets:
            response_scores = []
            for enemy_destination in enemy_targets:
                _check_deadline(deadline)
                if enemy_destination == destination:
                    response_scores.append(
                        _collision_action_score(state, destination, deadline)
                    )
                else:
                    response_scores.append(
                        _joint_move_score(
                            state,
                            destination,
                            enemy_destination,
                            score,
                            deadline,
                        )
                    )
            score = min(response_scores)
            average_response_score = sum(response_scores) / len(response_scores)
        else:
            average_response_score = score

        if state.placed is not None:
            distance = _chebyshev(destination, state.placed.pos)
            if distance <= 1:
                penalty = _active_bomb_penalty(state)
                score -= penalty
                average_response_score -= penalty

        # Preserve maximin as the primary objective; prefer the better average
        # response and larger first-step room only when worst cases tie.
        score_key = (score, average_response_score, first_space)
        if score_key > best_key:
            best_key = score_key
            best_action = move(direction)

    # Only spend the bomb when the opponent is visible, has no possible escape
    # even under a deliberately generous map model, and we have a known route
    # out that avoids every position the opponent could occupy. This avoids
    # speculative self-eliminations under fog of war.
    if state.has_bomb and state.opp is not None:
        for countdown in (2, 3, 4, 5):
            _check_deadline(deadline)
            can_escape, opponent_positions = _opponent_escape_analysis(
                board, state.opp, countdown, deadline
            )
            if not can_escape and _self_can_escape(
                board, countdown, opponent_positions, deadline
            ):
                return place_bomb(countdown)

    return best_action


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
    return (
        baseline_score
        + 0.55 * advantage
        + 1.8 * (our_exits - their_exits)
        + 4.0 * route_reserve
        + 3.0 * response_route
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
    reachable_by_step = [set() for _ in range(countdown + 1)]
    if not first_moves:
        # No normal move means the match is already won before bomb placement.
        return True, reachable_by_step

    # The opponent moves during the turn in which we place the bomb. Its
    # departure square then becomes a trail, so include it in future walls.
    future_walls = set(board.obstacles) | {bomb_pos, opponent}

    def explore(pos, steps_left: int, step: int, path: set[tuple[int, int]]) -> bool:
        _check_deadline(deadline)
        if steps_left == 0:
            return _chebyshev(pos, bomb_pos) > 1
        for nxt in _neighbors(board, pos, future_walls | path):
            path.add(nxt)
            reachable_by_step[step + 1].add(nxt)
            if explore(nxt, steps_left - 1, step + 1, path):
                path.remove(nxt)
                return True
            path.remove(nxt)
        return False

    # Trails are ignored after the first move to give the opponent extra
    # escape routes. Any safe path means the bomb is not a forced elimination.
    for destination in first_moves:
        if explore(destination, countdown, 0, {opponent, destination}):
            return True, reachable_by_step
    return False, reachable_by_step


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
            return _chebyshev(pos, bomb_pos) > 1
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


def _chebyshev(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _check_deadline(deadline: float) -> None:
    if perf_counter() >= deadline:
        raise TimeoutError("strategy evaluation deadline reached")
