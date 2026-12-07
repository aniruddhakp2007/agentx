import unittest
from unittest.mock import patch

from agent_state import decision_budget_ms, update_match_memory
from client.board import BoardState
from client.types import Action, EndInfo, PlacedBomb, StartInfo, TurnState, move, place_bomb
from play import on_match_end, on_turn, setup_match


def make_turn_state(
    *,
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
        t=3,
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

    def test_invalid_strategy_bomb_uses_fallback(self):
        state = make_turn_state(pos=(0, 0), obstacles={(0, 1)})

        with patch("play._evaluate_action", return_value=place_bomb(2)):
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


if __name__ == "__main__":
    unittest.main()
