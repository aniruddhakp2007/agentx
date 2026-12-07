import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_state import decision_budget_ms, update_match_memory
from client.board import BoardState
from client.types import Action, EndInfo, PlacedBomb, StartInfo, TurnState, move, place_bomb
from play import on_match_end, on_turn, setup_match


def make_turn_state(
    *,
    t=3,
    pos=(4, 4),
    opp=None,
    trails=(),
    obstacles=(),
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
        pickup=False,
        has_bomb=False,
        placed=placed,
        strikes=0,
        deadline_ms=0,
        board=board,
    )


class AgentIntegrationTests(unittest.TestCase):
    def test_setup_records_match_context_and_timeout(self):
        start = StartInfo(
            match_id="match-1",
            resume_token="resume",
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=[(1, 1)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )

        match_state = setup_match(start, {})

        self.assertEqual(match_state["match_id"], "match-1")
        self.assertEqual(match_state["opp_last_seen"], (4, 5))
        self.assertEqual(match_state["opp_last_seen_turn"], 0)
        self.assertEqual(match_state["player_start"], (4, 3))
        self.assertEqual(match_state["opponent_observed_pos"], (4, 5))
        self.assertEqual(match_state["turn_timeout_ms"], 3000)

    def test_decision_budget_is_bounded_and_keeps_response_margin(self):
        self.assertEqual(decision_budget_ms({"turn_timeout_ms": 3000}), 2300)
        self.assertEqual(decision_budget_ms({"turn_timeout_ms": 1000}), 850)
        self.assertEqual(decision_budget_ms({"turn_timeout_ms": 100}), 0)
        self.assertEqual(decision_budget_ms({"turn_timeout_ms": "invalid"}), 0)

    def test_turn_returns_serializable_legal_action(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})

        action = on_turn(state, {"tracked_bomb_pos": None}, {})
        wire_action = action.to_wire(state.t)

        self.assertEqual(wire_action["op"], "act")
        self.assertIn(wire_action["move"], state.board.legal_moves())

    def test_fallback_filters_active_bomb_square(self):
        bomb_pos = (4, 5)
        obstacles = {
            (row, col)
            for row in range(3, 6)
            for col in range(3, 6)
            if (row, col) not in {(4, 4), (4, 5), (4, 3)}
        }
        state = make_turn_state(
            pos=(4, 4),
            obstacles=obstacles,
            placed=PlacedBomb(pos=bomb_pos, pt=2, cd=3),
        )

        action = on_turn(state, {"turn_timeout_ms": 100}, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertEqual(action.dir, "W")

    def test_strategy_hook_receives_contract_and_action_is_used(self):
        state = make_turn_state()
        legal = state.board.legal_moves()
        match_state = {"turn_timeout_ms": 3000, "tracked_bomb_pos": None}
        expected = move(legal[-1])

        with (
            patch("play.time.perf_counter", side_effect=[100.0, 100.1]),
            patch("play.strategy.evaluate_action", return_value=expected) as evaluator,
        ):
            action = on_turn(state, match_state, {})

        self.assertEqual(action, expected)
        evaluator.assert_called_once()
        passed_state, passed_memory, passed_legal, fallback, deadline = (
            evaluator.call_args.args
        )
        self.assertIs(passed_state, state)
        self.assertIs(passed_memory, match_state)
        self.assertEqual(passed_legal, legal)
        self.assertEqual(fallback, move(legal[0]))
        self.assertAlmostEqual(deadline, 102.3)

    def test_on_turn_records_the_selected_action(self):
        state = make_turn_state()
        start = StartInfo(
            match_id="match-trajectory",
            resume_token="must-not-be-recorded",
            you="A",
            size=9,
            pos=(4, 4),
            opp_start=(4, 6),
            obstacles=[(1, 1)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        match_state = setup_match(start, {})
        expected = move("N")

        with patch("play.strategy.evaluate_action", return_value=expected):
            action = on_turn(state, match_state, {})

        self.assertEqual(action, expected)
        turn = match_state["_training_episode"]["turns"][0]
        self.assertEqual(turn["action"]["direction"], "N")
        self.assertIn("legal_actions", turn)
        self.assertEqual(turn["observation"]["pos"], [4, 4])

    def test_on_turn_records_selected_start_strategy_and_map_metrics(self):
        state = make_turn_state(t=1, pos=(4, 4))
        start = StartInfo(
            match_id="match-strategy-profile",
            resume_token="resume",
            you="A",
            size=9,
            pos=(4, 4),
            opp_start=(0, 0),
            obstacles=[],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        match_state = setup_match(start, {})

        on_turn(state, match_state, {})

        initial = match_state["_training_episode"]["initial"]
        self.assertEqual(initial["strategy_profile"], "territory")
        self.assertEqual(initial["strategy_metrics"]["start_exits"], 8)
        self.assertEqual(initial["strategy_metrics"]["reachable_cells"], 80)

    def test_on_turn_tracks_consecutive_opponent_motion_before_memory_update(self):
        start = StartInfo(
            match_id="match-opponent-motion",
            resume_token="resume",
            you="A",
            size=9,
            pos=(3, 4),
            opp_start=(5, 4),
            obstacles=[],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        match_state = setup_match(start, {})
        first = make_turn_state(t=1, pos=(3, 4), opp=(5, 4))
        second = make_turn_state(t=2, pos=(3, 4), opp=(4, 4))

        with patch("play.strategy.evaluate_action", return_value=move("N")):
            on_turn(first, match_state, {})
            on_turn(second, match_state, {})

        self.assertEqual(match_state["opp_last_motion"], (-1, 0))
        self.assertEqual(match_state["opp_opening_style"], "pressing")

    def test_timeout_fallback_is_still_recorded_for_training(self):
        state = make_turn_state()
        start = StartInfo(
            match_id="match-fallback",
            resume_token="resume",
            you="A",
            size=9,
            pos=(4, 4),
            opp_start=(4, 6),
            obstacles=[],
            turn_timeout_ms=100,
            max_strikes=3,
        )
        match_state = setup_match(start, {})

        action = on_turn(state, match_state, {})

        self.assertEqual(action, move(state.board.legal_moves()[0]))
        self.assertEqual(
            match_state["_training_episode"]["turns"][0]["action"]["direction"],
            action.dir,
        )

    def test_turn_without_legal_moves_surfaces_protocol_error(self):
        state = make_turn_state(
            pos=(0, 0),
            obstacles={(0, 1), (1, 0), (1, 1)},
        )

        with self.assertRaisesRegex(RuntimeError, "no legal movement action"):
            on_turn(state, {}, {})

    def test_evaluator_exception_uses_precomputed_legal_fallback(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})

        with patch("play._evaluate_action", side_effect=ValueError("bad state")):
            action = on_turn(state, {"turn_timeout_ms": 3000}, {})

        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_slow_evaluator_uses_fallback(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})

        with (
            patch("play._evaluate_action", return_value=move("S")),
            patch("play.time.perf_counter", side_effect=[0.0, 2.4]),
        ):
            action = on_turn(state, {"turn_timeout_ms": 3000}, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_strategy_timeout_uses_fallback(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})

        with patch("play.strategy.evaluate_action", side_effect=TimeoutError):
            action = on_turn(state, {"turn_timeout_ms": 3000}, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_invalid_strategy_bomb_uses_fallback(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})

        with patch("play._evaluate_action", return_value=place_bomb(2)):
            action = on_turn(state, {"turn_timeout_ms": 3000}, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_valid_strategy_bomb_is_accepted_and_tracked(self):
        state = make_turn_state()
        state.has_bomb = True
        match_state = {"turn_timeout_ms": 3000, "tracked_bomb_pos": None}

        with patch("play.strategy.evaluate_action", return_value=place_bomb(3)):
            action = on_turn(state, match_state, {})

        self.assertEqual(action, place_bomb(3))
        self.assertEqual(match_state["tracked_bomb_pos"], state.pos)

    def test_invalid_strategy_bomb_countdown_uses_fallback(self):
        state = make_turn_state()
        state.has_bomb = True
        invalid_action = Action(kind="BOMB", cd=9)
        match_state = {"turn_timeout_ms": 3000, "tracked_bomb_pos": None}

        with patch("play.strategy.evaluate_action", return_value=invalid_action):
            action = on_turn(state, match_state, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())
        self.assertIsNone(match_state["tracked_bomb_pos"])

    def test_illegal_strategy_move_uses_fallback(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})
        invalid_action = Action(kind="MOVE", dir="E")

        with patch("play.strategy.evaluate_action", return_value=invalid_action):
            action = on_turn(state, {"turn_timeout_ms": 3000}, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_memory_tracks_opponent_and_active_bomb(self):
        state = make_turn_state(
            opp=(4, 6),
            placed=PlacedBomb(pos=(4, 4), pt=5, cd=2),
        )
        memory = {}

        update_match_memory(state, memory)

        self.assertEqual(memory["opp_last_seen"], (4, 6))
        self.assertEqual(memory["opp_last_seen_turn"], 3)
        self.assertEqual(memory["tracked_bomb_pos"], (4, 4))

    def test_blast_clears_trails_but_preserves_fixed_obstacles(self):
        obstacle = (4, 5)
        state = make_turn_state(
            pos=(1, 1),
            trails={(4, 4), (5, 5), (6, 6), (7, 7)},
            obstacles={obstacle},
        )
        memory = {"tracked_bomb_pos": (5, 5)}

        update_match_memory(state, memory)

        self.assertFalse({(4, 4), (5, 5), (6, 6)} & state.board.trails)
        self.assertIn((7, 7), state.board.trails)
        self.assertIn(obstacle, state.board.obstacles)
        self.assertIsNone(memory["tracked_bomb_pos"])

    def test_match_end_updates_tournament_record(self):
        tournament = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}
        end = EndInfo(winner="A", reason="opponent trapped", t=12, you="A")

        on_match_end(end, {}, tournament)

        self.assertEqual(tournament, {"matches": 1, "wins": 1, "draws": 0, "losses": 0})

    def test_match_end_persists_training_episode(self):
        state = make_turn_state()
        start = StartInfo(
            match_id="match-persisted",
            resume_token="resume",
            you="A",
            size=9,
            pos=(4, 4),
            opp_start=(4, 6),
            obstacles=[],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        match_state = setup_match(start, {})
        tournament = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "episodes.jsonl"
            with patch("training_data.EPISODE_LOG_PATH", log_path):
                on_turn(state, match_state, tournament)
                on_match_end(
                    EndInfo(winner="A", reason="NO_MOVES", t=19, you="A"),
                    match_state,
                    tournament,
                )

            episode = json.loads(log_path.read_text(encoding="utf-8").strip())

        self.assertEqual(episode["match_id"], "match-persisted")
        self.assertEqual(len(episode["turns"]), 1)
        self.assertEqual(episode["turns"][0]["reward"], 1.0)
        self.assertTrue(episode["turns"][0]["done"])


if __name__ == "__main__":
    unittest.main()
