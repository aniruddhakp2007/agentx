import unittest
from time import perf_counter
from unittest.mock import patch

from client.board import BoardState
from client.types import Action, PlacedBomb, TurnState, move
import strategy
from strategy import (
    _bomb_trap_countdown,
    _collision_action_score,
    _hidden_territory_advantage,
    _joint_move_score,
    _opponent_escape_analysis,
    _possible_opponent_positions,
    _opponent_trail_escape_analysis,
    _perimeter_commitment_penalty,
    _select_start_strategy,
    evaluate_action,
)


def make_state(
    *,
    t=4,
    pos=(4, 4),
    opp=None,
    obstacles=(),
    trails=(),
    pickup=False,
    has_bomb=False,
    placed=None,
):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        obstacles=set(obstacles),
        trails=set(trails),
    )
    board.mark_vision(pos)
    return TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=list(trails),
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=0,
        board=board,
    )


def make_bomb_trap_state(*, safe_escape=True, open_alternate=False):
    passable = {(3, 2), (4, 2), (4, 3), (4, 4), (5, 4), (5, 5)}
    if safe_escape:
        passable.add((4, 6))
    if open_alternate:
        passable.update({(2, 2), (1, 2)})
    obstacles = {
        (row, col)
        for row in range(9)
        for col in range(9)
        if (row, col) not in passable
    }
    return make_state(
        t=4,
        pos=(4, 4),
        opp=(4, 2),
        obstacles=obstacles,
        has_bomb=True,
    )


class StrategyTests(unittest.TestCase):
    def evaluate(self, state, match_state=None):
        legal = state.board.legal_moves()
        fallback = move(legal[0])
        action = evaluate_action(
            state,
            match_state or {},
            legal,
            fallback,
            perf_counter() + 0.5,
        )
        self.assertIsInstance(action, Action)
        if action.kind == "MOVE":
            self.assertIn(action.dir, legal)
        else:
            self.assertEqual(action.kind, "BOMB")
            self.assertTrue(state.has_bomb)
            self.assertIn(action.cd, (2, 3, 4, 5))
        return action

    def test_chooses_only_from_legal_moves(self):
        state = make_state(pos=(4, 4), opp=(4, 6), obstacles={(3, 4), (5, 4)})

        self.evaluate(state)

    def test_selects_strategy_profile_from_start_map_shape(self):
        deadline = perf_counter() + 0.5
        open_map = make_state(t=1, pos=(4, 4), opp=(0, 0))
        corridor_cells = {(4, 4), (3, 4), (5, 4), (0, 0)}
        corridor_obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in corridor_cells
        }
        corridor_map = make_state(
            t=1,
            pos=(4, 4),
            opp=(0, 0),
            obstacles=corridor_obstacles,
        )
        balanced_map = make_state(
            t=1,
            pos=(4, 4),
            opp=(0, 0),
            obstacles={(3, 3), (3, 4), (3, 5), (4, 3)},
        )

        self.assertEqual(
            _select_start_strategy(open_map, {}, deadline)[0],
            "territory",
        )
        self.assertEqual(
            _select_start_strategy(corridor_map, {}, deadline)[0],
            "corridor",
        )
        self.assertEqual(
            _select_start_strategy(balanced_map, {}, deadline)[0],
            "balanced",
        )

    def test_prefers_sustained_exits_in_recorded_corridor_loss(self):
        rows = [
            "...#.....",
            ".###.##..",
            ".####....",
            ".##.###..",
            ".##....#.",
            ".##.#..#.",
            ".#.#...#.",
            "..#####..",
            ".....#...",
        ]
        obstacles = {
            (row, col)
            for row, cells in enumerate(rows)
            for col, cell in enumerate(cells)
            if cell == "#"
        }
        state = make_state(pos=(1, 4), obstacles=obstacles)
        state.board.visited_vision = {
            (row, col)
            for row in range(state.board.size)
            for col in range(state.board.size)
        }

        action = self.evaluate(state, {"opp_last_seen": (6, 3)})

        self.assertEqual(action.dir, "NE")

    def test_plans_past_the_locally_open_edge_route(self):
        state = make_state(
            pos=(7, 6),
            obstacles={(3, 2), (5, 6)},
            trails={
                (1, 5), (2, 4), (2, 6), (3, 4), (3, 6), (4, 6), (5, 4),
                (5, 7), (6, 4), (6, 6), (7, 4),
            },
            pickup=True,
        )
        state.t = 9
        state.board.visited_vision = {
            (row, col)
            for row in range(state.board.size)
            for col in range(state.board.size)
            if abs(row - 7) <= 2 and abs(col - 6) <= 2
        }

        action = self.evaluate(state)

        self.assertEqual(action.dir, "W")

    def test_avoids_outer_edge_commitment_when_an_inner_route_is_available(self):
        state = make_state(
            t=11,
            pos=(1, 7),
            opp=(2, 7),
            obstacles={(3, 0), (3, 6), (5, 2), (5, 8)},
            trails={
                (0, 2), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
                (2, 2), (2, 4), (3, 2), (3, 7), (4, 3), (4, 5),
            },
            pickup=True,
        )
        state.board.visited_vision = {
            (row, col)
            for row, end in enumerate((9, 9, 9, 9, 7, 6, 6))
            for col in range(1 if row == 6 else 0, end)
        }
        match_state = {
            "start_strategy": "territory",
            "opp_last_seen": (3, 7),
            "opp_last_seen_turn": 10,
            "opp_last_motion": (-1, 0),
            "opp_motion_turn": 11,
            "opp_motion_pattern": "single",
        }

        action = self.evaluate(state, match_state)

        self.assertEqual(action.dir, "SW")

    def test_keeps_perimeter_moves_when_no_inward_move_is_legal(self):
        state = make_state(pos=(0, 0), opp=(8, 8))
        legal = state.board.legal_moves()

        for direction in legal:
            destination = state.board.simulate_move(direction)
            self.assertEqual(
                _perimeter_commitment_penalty(state.board, destination, legal),
                0.0,
            )

    def test_avoids_a_plausible_hidden_opponent_approach(self):
        state = make_state(
            pos=(6, 1),
            obstacles={(4, 3), (4, 5)},
            trails={
                (1, 5), (2, 4), (2, 6), (3, 4), (3, 7), (4, 1), (4, 7),
                (5, 1), (5, 4), (5, 7), (6, 2), (6, 3), (6, 4), (6, 7),
                (7, 2), (7, 4), (7, 5), (7, 6), (8, 3),
            },
            pickup=True,
        )
        state.t = 14
        state.board.visited_vision = {
            (row, col)
            for row in range(state.board.size)
            for col in range(state.board.size)
            if abs(row - 6) <= 2 and abs(col - 1) <= 2
        }

        action = self.evaluate(
            state,
            {"opp_last_seen": (5, 4), "opp_last_seen_turn": 1},
        )

        self.assertEqual(action.dir, "W")

    def test_accounts_for_escape_routes_after_opponent_response(self):
        state = make_state(
            pos=(0, 1),
            opp=(2, 2),
            obstacles={(0, 4), (3, 0), (5, 8), (8, 4)},
            trails={
                (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
                (2, 1), (2, 4), (2, 5), (2, 7), (3, 2), (3, 3), (3, 4),
                (3, 6), (3, 7), (4, 2), (4, 3), (4, 6), (5, 2), (5, 3),
                (5, 4), (5, 5), (5, 6), (6, 1), (6, 4), (6, 6), (7, 2),
                (7, 3), (7, 4), (7, 6),
            },
            pickup=True,
        )

        action = self.evaluate(state, {"opp_last_seen": (2, 2), "opp_last_seen_turn": 22})

        self.assertEqual(action.dir, "W")

    def test_hidden_opponent_belief_keeps_stale_unseen_cells_only(self):
        state = make_state(pos=(4, 4))
        state.t = 4
        blocked = set(state.board.obstacles) | set(state.board.trails) | {state.pos}

        possible = _possible_opponent_positions(
            state,
            {"opp_last_seen": (4, 8), "opp_last_seen_turn": 0},
            blocked,
        )

        self.assertTrue(possible)
        self.assertTrue(all(not state.board.in_vision(*pos) for pos in possible))

    def test_last_seen_opponent_cell_remains_a_distance_source(self):
        state = make_state(pos=(4, 4))
        opponent = (4, 8)
        blocked = {state.pos, opponent}
        original_distances = strategy._multi_source_distances

        def verify_sources(board, starts, distance_blocked, deadline):
            self.assertEqual(starts, {opponent})
            self.assertNotIn(opponent, distance_blocked)
            return original_distances(board, starts, distance_blocked, deadline)

        with patch.object(
            strategy,
            "_multi_source_distances",
            side_effect=verify_sources,
        ):
            _hidden_territory_advantage(
                state.board,
                (4, 3),
                {opponent},
                blocked,
                perf_counter() + 0.5,
            )

    def test_hidden_opponent_map_belief_changes_move_selection(self):
        obstacles = {
            (0, 3), (0, 6), (0, 8), (1, 6), (3, 2), (4, 2), (5, 3),
            (6, 2), (6, 8), (7, 1), (7, 2), (8, 0), (8, 3), (8, 8),
        }
        state = make_state(pos=(4, 4), obstacles=obstacles)
        state.t = 1
        baseline = self.evaluate(state)

        with patch.object(
            strategy,
            "_possible_opponent_positions",
            return_value={(4, 7)},
        ):
            informed_action = self.evaluate(state)

        self.assertEqual(baseline.dir, "NE")
        self.assertEqual(informed_action.dir, "N")

    def test_prefers_multiple_sustainable_follow_up_moves(self):
        rows = [
            ".........",
            ".#.......",
            "..#.#....",
            ".#.#.#...",
            "..#.S##..",
            ".......#.",
            "..##.#.#.",
            ".###..#..",
            ".........",
        ]
        obstacles = {
            (row, col)
            for row, cells in enumerate(rows)
            for col, cell in enumerate(cells)
            if cell == "#"
        }
        state = make_state(pos=(4, 4), obstacles=obstacles)

        action = self.evaluate(state)

        self.assertEqual(action.dir, "W")

    def test_returns_fallback_when_deadline_has_expired(self):
        state = make_state(pos=(4, 4))
        legal = state.board.legal_moves()
        fallback = move(legal[-1])

        action = evaluate_action(
            state,
            {},
            legal,
            fallback,
            perf_counter() - 0.01,
        )

        self.assertEqual(action, fallback)

    def test_does_not_chase_pickup_into_immediate_dead_end(self):
        blocked = {
            (3, 3), (3, 4), (3, 5), (4, 5),
            (5, 3), (5, 4), (5, 5),
        }
        state = make_state(
            pos=(4, 3),
            obstacles=blocked,
            pickup=True,
        )

        action = self.evaluate(state)

        self.assertNotEqual(action.dir, "E")

    def test_does_not_place_bomb_on_distant_untrapped_opponent(self):
        state = make_state(pos=(4, 4), opp=(0, 0), has_bomb=True)

        action = self.evaluate(state)

        self.assertEqual(action.kind, "MOVE")

    def test_uses_bomb_when_opponent_is_trapped_and_escape_is_safe(self):
        passable = {(4, 4), (4, 5), (3, 5), (3, 4), (5, 3), (6, 2)}
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in passable
        }
        state = make_state(
            pos=(4, 4),
            opp=(4, 5),
            obstacles=obstacles,
            has_bomb=True,
        )

        action = self.evaluate(state)

        self.assertEqual(action.kind, "BOMB")
        self.assertEqual(action.cd, 2)

    def test_does_not_bomb_on_open_board_with_nearby_opponent(self):
        state = make_state(pos=(4, 4), opp=(4, 6), has_bomb=True)

        action = self.evaluate(state)

        self.assertEqual(action.kind, "MOVE")

    def test_bombs_into_a_tracked_corridor_only_when_our_escape_is_safe(self):
        state = make_bomb_trap_state()
        deadline = perf_counter() + 0.5
        memory = {
            "opp_last_motion": (0, 1),
            "opp_motion_turn": state.t,
            "opp_motion_pattern": "straight",
        }

        self.assertTrue(
            _opponent_escape_analysis(
                state.board,
                state.opp,
                2,
                deadline,
            )[0]
        )
        can_escape, opponent_positions = _opponent_trail_escape_analysis(
            state.board,
            state.opp,
            2,
            deadline,
        )
        self.assertFalse(can_escape)
        self.assertTrue(
            strategy._self_can_escape(
                state.board,
                2,
                opponent_positions,
                deadline,
            )
        )
        self.assertEqual(
            _bomb_trap_countdown(state, memory, deadline),
            2,
        )

    def test_evaluator_uses_a_safe_trap_bomb_instead_of_a_nonwinning_move(self):
        state = make_bomb_trap_state()
        legal = state.board.legal_moves()
        fallback = move(legal[0])
        memory = {
            "opp_last_motion": (0, 1),
            "opp_motion_turn": state.t,
            "opp_motion_pattern": "straight",
        }

        with (
            patch.object(strategy, "_opponent_escape_analysis", return_value=(True, [])),
            patch.object(strategy, "_joint_move_score", return_value=0.0),
            patch.object(strategy, "_collision_action_score", return_value=0.0),
        ):
            action = evaluate_action(
                state,
                memory,
                legal,
                fallback,
                perf_counter() + 0.5,
            )

        self.assertEqual(action.kind, "BOMB")
        self.assertEqual(action.cd, 2)

    def test_does_not_bomb_when_heading_or_open_route_is_uncertain(self):
        state = make_bomb_trap_state()
        deadline = perf_counter() + 0.5
        memory = {
            "opp_last_motion": (0, 1),
            "opp_motion_turn": state.t,
            "opp_motion_pattern": "single",
        }

        self.assertIsNone(_bomb_trap_countdown(state, memory, deadline))

        memory["opp_motion_pattern"] = "straight"
        memory["opp_motion_turn"] = state.t - 1
        self.assertIsNone(_bomb_trap_countdown(state, memory, deadline))

        memory["opp_motion_turn"] = state.t
        memory["opp_last_motion"] = (0, -1)
        self.assertIsNone(_bomb_trap_countdown(state, memory, deadline))

        open_state = make_bomb_trap_state(open_alternate=True)
        memory["opp_last_motion"] = (0, 1)
        self.assertIsNone(
            _bomb_trap_countdown(open_state, memory, deadline)
        )

    def test_does_not_place_trap_bomb_without_a_safe_self_escape(self):
        state = make_bomb_trap_state(safe_escape=False)
        deadline = perf_counter() + 0.5
        memory = {
            "opp_last_motion": (0, 1),
            "opp_motion_turn": state.t,
            "opp_motion_pattern": "straight",
        }

        self.assertIsNone(_bomb_trap_countdown(state, memory, deadline))

    def test_does_not_bomb_when_opponent_already_has_no_legal_moves(self):
        passable = {(4, 4), (4, 6), (3, 4)}
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in passable
        }
        state = make_state(
            pos=(4, 4),
            opp=(4, 6),
            obstacles=obstacles,
            has_bomb=True,
        )

        action = self.evaluate(state)

        self.assertEqual(action.kind, "MOVE")

    def test_bomb_clears_choke_trails_only_with_safe_escape(self):
        pos = (4, 4)
        opp = (0, 0)
        trails = {(3, 3), (3, 4), (3, 5), (4, 5), (5, 3), (5, 4), (5, 5)}
        passable = {pos, (4, 3), (3, 2), opp, (0, 1), (0, 2)} | trails
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in passable
        }
        state = make_state(
            pos=pos,
            opp=opp,
            obstacles=obstacles,
            trails=trails,
            has_bomb=True,
        )

        action = self.evaluate(state)

        self.assertEqual(action.kind, "BOMB")
        self.assertEqual(action.cd, 2)

    def test_takes_forced_move_win_before_spending_bomb(self):
        state = make_state(pos=(4, 4), opp=(0, 0), has_bomb=True)
        with (
            patch.object(strategy, "_opponent_targets", return_value={(0, 1)}),
            patch.object(strategy, "_joint_move_score", return_value=10000.0),
            patch.object(strategy, "_bomb_rescue_countdown") as bomb_rescue,
        ):
            action = strategy.evaluate_action(
                state,
                {},
                ["N"],
                move("N"),
                perf_counter() + 0.5,
            )

        self.assertEqual(action, move("N"))
        bomb_rescue.assert_not_called()

    def test_keeps_bomb_when_normal_route_is_still_viable(self):
        state = make_state(pos=(4, 4), opp=(0, 0), has_bomb=True)
        with patch.object(strategy, "_bomb_rescue_countdown") as bomb_rescue:
            action = strategy.evaluate_action(
                state,
                {},
                ["N"],
                move("N"),
                perf_counter() + 0.5,
            )

        self.assertEqual(action, move("N"))
        bomb_rescue.assert_not_called()

    def test_observes_consecutive_opponent_motion_and_classifies_pressure(self):
        memory = {
            "player_start": (3, 4),
            "opponent_observed_pos": (5, 4),
            "opponent_observed_turn": 1,
        }
        state = make_state(t=2, pos=(3, 4), opp=(4, 4))

        strategy.observe_opponent(state, memory)

        self.assertEqual(memory["opp_last_motion"], (-1, 0))
        self.assertEqual(memory["opp_opening_style"], "pressing")

    def test_confirms_straight_heading_after_two_consecutive_moves(self):
        memory = {
            "player_start": (3, 4),
            "opponent_observed_pos": (5, 4),
            "opponent_observed_turn": 1,
        }

        strategy.observe_opponent(
            make_state(t=2, pos=(3, 4), opp=(4, 4)),
            memory,
        )
        strategy.observe_opponent(
            make_state(t=3, pos=(3, 4), opp=(3, 4)),
            memory,
        )

        self.assertEqual(memory["opp_motion_history"], ((-1, 0), (-1, 0)))
        self.assertEqual(memory["opp_motion_pattern"], "straight")

    def test_weights_predicted_move_by_motion_confidence(self):
        state = make_state(t=3, pos=(3, 4), opp=(4, 4))
        memory = {
            "opp_last_motion": (-1, 0),
            "opp_motion_turn": 3,
            "opp_motion_pattern": "straight",
        }

        self.assertEqual(
            strategy._opponent_response_weight(state, memory, (3, 4)),
            5.0,
        )
        self.assertEqual(
            strategy._opponent_response_weight(state, memory, (4, 5)),
            1.0,
        )
        memory["opp_motion_pattern"] = "turning"
        self.assertEqual(
            strategy._opponent_response_weight(state, memory, (3, 4)),
            2.5,
        )

    def test_opening_plan_counterflanks_lateral_opponent(self):
        memory = {
            "player_start": (3, 4),
            "opponent_observed_pos": (5, 4),
            "opponent_observed_turn": 1,
        }
        state = make_state(t=2, pos=(3, 4), opp=(5, 5))

        strategy.observe_opponent(state, memory)

        self.assertEqual(memory["opp_opening_style"], "flank_right")
        self.assertGreater(
            strategy._opening_strategy_bonus(state, memory, (3, 3)),
            strategy._opening_strategy_bonus(state, memory, (3, 5)),
        )

    def test_opening_style_bonus_expires_after_first_five_turns(self):
        state = make_state(t=6, pos=(3, 4), opp=(5, 5))

        bonus = strategy._opening_strategy_bonus(
            state,
            {"opp_opening_style": "flank_right"},
            (3, 3),
        )

        self.assertEqual(bonus, 0.0)

    def test_does_not_infer_opponent_motion_across_hidden_turns(self):
        memory = {
            "player_start": (3, 4),
            "opponent_observed_pos": (5, 4),
            "opponent_observed_turn": 1,
            "opp_motion_history": ((-1, 0),),
            "opp_motion_pattern": "single",
        }
        state = make_state(t=3, pos=(3, 4), opp=(3, 4))

        strategy.observe_opponent(state, memory)

        self.assertNotIn("opp_last_motion", memory)
        self.assertNotIn("opp_opening_style", memory)
        self.assertEqual(memory["opp_motion_history"], ())
        self.assertIsNone(memory["opp_motion_pattern"])

    def test_open_board_gives_opponent_an_escape_route(self):
        state = make_state(pos=(4, 4), opp=(4, 6), has_bomb=True)

        can_escape, reachable = _opponent_escape_analysis(
            state.board,
            state.opp,
            2,
            perf_counter() + 0.5,
        )

        self.assertTrue(can_escape)
        self.assertTrue(reachable[1])
        self.assertTrue(reachable[2])

    def test_avoids_active_bomb_square(self):
        state = make_state(
            pos=(4, 4),
            placed=PlacedBomb(pos=(4, 5), pt=2, cd=3),
        )

        action = self.evaluate(state)

        self.assertNotEqual(action.dir, "E")

    def test_collision_scores_forced_win_loss_and_draw(self):
        pos = (4, 4)
        opp = (4, 6)
        contested = (4, 5)

        def score_for(passable):
            obstacles = {
                (row, col)
                for row in range(9)
                for col in range(9)
                if (row, col) not in passable
            }
            state = make_state(pos=pos, opp=opp, obstacles=obstacles)
            return _collision_action_score(
                state,
                contested,
                perf_counter() + 0.5,
            )

        self.assertEqual(score_for({pos, opp, contested, (3, 4)}), 10000.0)
        self.assertEqual(score_for({pos, opp, contested, (3, 6)}), -10000.0)
        self.assertEqual(score_for({pos, opp, contested}), 0.0)

    def test_joint_response_scores_immediate_survival_outcomes(self):
        pos = (4, 3)
        opp = (4, 6)
        our_destination = (4, 4)
        their_destination = (4, 5)

        def score_for(passable):
            obstacles = {
                (row, col)
                for row in range(9)
                for col in range(9)
                if (row, col) not in passable
            }
            state = make_state(pos=pos, opp=opp, obstacles=obstacles)
            return _joint_move_score(
                state,
                our_destination,
                their_destination,
                250.0,
                perf_counter() + 0.5,
            )

        shared = {pos, opp, our_destination, their_destination}
        self.assertEqual(score_for(shared | {(3, 3)}), 10000.0)
        self.assertEqual(score_for(shared | {(3, 6)}), -10000.0)
        self.assertEqual(score_for(shared), 0.0)

    def test_joint_response_prefers_reducing_opponent_followup_mobility(self):
        state = make_state(pos=(4, 3), opp=(4, 6))
        ours = (4, 4)
        theirs = (4, 5)

        def score_for(opponent_route):
            def route_score(_board, start, _blocked, _depth, _deadline):
                return 4.0 if start == ours else opponent_route

            with (
                patch.object(strategy, "_territory_advantage", return_value=0.0),
                patch.object(strategy, "_escape_route_reserve", return_value=1),
                patch.object(strategy, "_route_horizon_score", side_effect=route_score),
            ):
                return _joint_move_score(
                    state,
                    ours,
                    theirs,
                    100.0,
                    perf_counter() + 0.5,
                )

        self.assertGreater(score_for(1.0), score_for(8.0))

    def test_prefers_better_average_when_worst_response_ties(self):
        state = make_state(pos=(4, 4), opp=(0, 0))
        enemy_targets = {(0, 1), (1, 0)}

        def response_score(_state, ours, theirs, _baseline, _deadline):
            if ours == (3, 4):
                return 0.0 if theirs == (0, 1) else 10.0
            return 0.0 if theirs == (0, 1) else 4.0

        with (
            patch.object(strategy, "_opponent_targets", return_value=enemy_targets),
            patch.object(strategy, "_joint_move_score", side_effect=response_score),
        ):
            action = strategy.evaluate_action(
                state,
                {},
                ["N", "E"],
                move("E"),
                perf_counter() + 0.5,
            )

        self.assertEqual(action, move("N"))

    def test_uses_observed_opponent_heading_when_worst_cases_tie(self):
        state = make_state(pos=(4, 4), opp=(0, 0))
        enemy_targets = {(0, 1), (1, 0)}

        def response_score(_state, ours, theirs, _baseline, _deadline):
            if ours == (3, 4):
                return 0.0 if theirs == (1, 0) else 10.0
            return 4.0 if theirs == (1, 0) else 0.0

        memory = {
            "opp_last_motion": (1, 0),
            "opp_motion_turn": state.t,
            "opp_motion_pattern": "straight",
        }
        with (
            patch.object(strategy, "_opponent_targets", return_value=enemy_targets),
            patch.object(strategy, "_joint_move_score", side_effect=response_score),
        ):
            action = strategy.evaluate_action(
                state,
                memory,
                ["N", "E"],
                move("E"),
                perf_counter() + 0.5,
            )

        self.assertEqual(action, move("E"))

    def test_selects_forced_win_from_opponent_collision(self):
        pos = (4, 4)
        opp = (4, 6)
        contested = (4, 5)
        passable = {pos, opp, contested, (3, 4)}
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in passable
        }
        state = make_state(pos=pos, opp=opp, obstacles=obstacles)

        action = self.evaluate(state)

        self.assertEqual(action.dir, "E")


if __name__ == "__main__":
    unittest.main()
